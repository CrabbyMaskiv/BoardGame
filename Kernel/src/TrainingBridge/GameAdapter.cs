using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.IO;
using System.Text;

namespace BoardGame.TrainingBridge;

public sealed class GameAdapter
{
    private readonly MatchManager manager = MatchManager.Instance;
    private readonly CommandDispatcher dispatcher = new();
    private readonly RosterLoader rosterLoader;
    private readonly List<object> events = new();
    private TrainingConfig config = new();
    private bool initialized, ended;
    private int steps;
    private int gameSeconds;
    private int phaseActions;
    private bool PhaseLimitReached => phaseActions >= config.MaxActionsPerPhase;
    private int? seed;
    private string terminalOutput = "";

    // Capture synchronously around one operation, while preserving stderr diagnostics.
    private void CaptureOutput(Action operation)
    {
        var stdout = Console.Out;
        var stderr = Console.Error;
        using var capture = new StepLogWriter(stderr);
        Console.SetOut(capture);
        Console.SetError(capture);
        try { operation(); }
        finally
        {
            Console.SetOut(stdout);
            Console.SetError(stderr);
            terminalOutput = capture.Text;
        }
    }

    private sealed class StepLogWriter : TextWriter
    {
        private readonly TextWriter destination;
        private readonly StringBuilder text = new();
        public StepLogWriter(TextWriter destination) => this.destination = destination;
        public override Encoding Encoding => destination.Encoding;
        public string Text => text.ToString();
        public override void Write(char value) { text.Append(value); destination.Write(value); }
        public override void Write(string? value) { text.Append(value); destination.Write(value); }
        public override void Flush() => destination.Flush();
    }
    private string episodeId = Guid.NewGuid().ToString("N");

    private readonly Func<object, Formation>? choose;
    private bool sampling;
    private int nextSeconds;

    public GameAdapter(Func<object, Formation>? choose = null)
    {
        this.choose = choose;
        rosterLoader = new RosterLoader(manager);
        manager.EventOccurred += e => events.Add(new
        {
            type = e.GetType().Name,
            data = JsonSerializer.SerializeToElement(e, e.GetType(), Protocol.Json)
        });
    }

    public object Initialize(int? seed, TrainingConfig config, bool sample = false)
    {
        if (initialized && !(sample && sampling))
            throw new InvalidOperationException("One episode per process; reset by restarting the process");
        config.Validate();
        // A sample-only process never advances a game. Each new roster still needs a unique snapshot ID.
        if (sample) episodeId = Guid.NewGuid().ToString("N");
        sampling = sample;
        events.Clear();
        this.config = config;
        this.seed = seed;
        DiceManager.Instance.SetSeed(seed);
        IMatchSetupPolicy setup = config.RandomizeSetup ? new RandomSetupPolicy(seed) : new FixedSetupPolicy();
        if (config.LearnedSetup)
        {
            if (choose == null) throw new InvalidOperationException("No setup callback");
            setup = new LearnedSetupPolicy(roster => choose(new {
                roster, elapsed = nextSeconds, limit = config.MaxGameSeconds,
                steps_left = config.MaxSteps - steps - (initialized && !sampling ? 1 : 0),
                target = config.TargetScore
            }));
        }
        manager.SetInteraction(new TrainingInteraction(config.OffenseMode, setup));
        CaptureOutput(() =>
        {
            rosterLoader.Load(config.Rosters);
            manager.StartMatch();
        });
        initialized = true;
        return Result(0, null, false, null);
    }

    public object Step(JsonElement action)
    {
        if (!initialized || ended || sampling) throw new InvalidActionException("Initialize a new episode before stepping");
        var executor = new ActionExecutor(manager, dispatcher);
        bool forcedProceed = PhaseLimitReached;
        string command = executor.Prepare(action, forcedProceed); // Rejections leave this episode usable.
        events.Clear();
        int side = manager.currentTurnSide;
        int offenseSide = manager.currentOffenseSide;
        bool proceeds = command == "proceed";
        // The defensive proceed resolves one game second, including on a change of possession.
        bool resolvesTurn = proceeds && side != offenseSide;
        nextSeconds = gameSeconds + (resolvesTurn ? 1 : 0);
        int before = manager.Score[0] - manager.Score[1];
        CaptureOutput(() => executor.Execute(command)); // Execution errors may leave partial state; host then exits.
        steps++;
        if (proceeds || side != manager.currentTurnSide || offenseSide != manager.currentOffenseSide)
            phaseActions = 0;
        else if (config.MaxActionsPerPhase.HasValue)
            phaseActions++;
        if (resolvesTurn) gameSeconds++;
        bool terminated = manager.Score.Any(score => score >= config.TargetScore);
        string? cutoff = null;
        if (!terminated)
        {
            if (gameSeconds >= config.MaxGameSeconds) cutoff = "max_game_seconds";
            else if (steps >= config.MaxSteps) cutoff = "max_steps";
        }
        ended = terminated || cutoff != null;
        double reward = manager.Score[0] - manager.Score[1] - before;
        if (config.WinRewardHalfLifeSeconds is double halfLife)
        {
            int lead = manager.Score[0] - manager.Score[1];
            reward = 0;
            if (terminated)
                reward = (manager.Score[0] >= config.TargetScore ? 1 : -1)
                    * Math.Exp(-Math.Log(2) * (gameSeconds / halfLife));
            else if (config.TimeoutScorePaceReward && cutoff == "max_game_seconds" && lead != 0)
            {
                double projectedTime = (double)gameSeconds * config.TargetScore / Math.Max(manager.Score[0], manager.Score[1]);
                reward = Math.Sign(lead) * Math.Exp(-Math.Log(2) * (projectedTime / halfLife));
            }
        }
        return Result(reward, side, terminated, cutoff, forcedProceed);
    }

    private object Result(double reward, int? actingSide, bool terminated, string? cutoff, bool forcedProceed = false)
    {
        string snapshotId = $"{episodeId}:{steps}";
        return new
        {
            observation = new
            {
                decision_side = ended ? (int?)null : manager.currentTurnSide,
                phase = ended ? "finished" : "action",
                match_clock = new { elapsed_seconds = gameSeconds, limit_seconds = config.MaxGameSeconds,
                    steps_remaining = config.MaxSteps - steps },
                phase_actions_remaining = config.MaxActionsPerPhase - phaseActions,
                state = JsonSerializer.Deserialize<JsonElement>(SnapshotWriter.SerializeState(manager, snapshotId, config.IncludeShotEstimates)),
                feasible = new[] {
                    JsonSerializer.Deserialize<JsonElement>(DefenseFocusPlan.Templates(manager, 0, snapshotId, PhaseLimitReached)),
                    JsonSerializer.Deserialize<JsonElement>(DefenseFocusPlan.Templates(manager, 1, snapshotId, PhaseLimitReached)) }
            },
            rewards = new[] { reward, reward == 0 ? 0 : -reward }, terminated, truncated = cutoff != null,
            info = new
            {
                episode_id = episodeId, step_id = steps, seed, acting_side = actingSide,
                forced_proceed = forcedProceed,
                action_accepted = true, config, events = events.ToArray(), terminal_output = terminalOutput,
                termination_reason = terminated ? "target_score" : cutoff
            }
        };
    }
}
