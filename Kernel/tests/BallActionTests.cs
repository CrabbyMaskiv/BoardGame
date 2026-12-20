using System;
using System.Linq;
using BoardGame.TrainingBridge;

namespace BoardGame.Tests;

internal static class BallActionTests
{
    private static readonly MatchManager Match = MatchManager.Instance;

    // Force the same turnover as the failed creative pass without depending on dice rolls.
    private sealed class OutOfBoundsPass(Player player) : CreativePassSkill(player)
    {
        public override PassResult Resolve() => new() { outOfBounds = true };
    }

    private sealed class CompletedPass(Player player) : PassSkill(player)
    {
        public override PassResult Resolve() => new() { target = this.target };
    }

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new Exception("Ball actions: " + message);
    }

    private static Player Setup()
    {
        Match.SetPlayerCounts(2, 2);
        Match.currentTurnSide = Match.currentOffenseSide = 0;
        for (int side = 0; side < 2; side++)
        for (int index = 0; index < 2; index++)
        {
            var player = new Player($"P{side}{index}", 3, 2, 50, 2, 2-index, 2, 50);
            player.SetSide(side);
            Match.Players[side][index] = player;
        }
        var handler = new FixedSetupPolicy().SetupHalfCourt(Match);
        handler.SetHasBall(true);
        handler.StartTurnMobility(10);
        return handler;
    }

    private static void ExclusiveActions()
    {
        var p = Setup();
        PassSkill[] passes = [p.Pass, new CreativePassSkill(p), new PocketPassSkill(p), new LobPassSkill(p)];
        ISkill[] shots = [p.Shoot, p.ContestedShot, new ToughShotSkill(p), new PullUpShotSkill(p),
            new SpinMoveShotSkill(p), new StepbackShotSkill(p), new PostUpFadeSkill(p), new PostUpFinishSkill(p)];
        foreach (var pass in passes)
        {
            pass.Use(1);
            Check(p.PendingPass == pass, "pass should queue");
            var resources = (p.mobility, p.stamina);
            foreach (var shot in shots)
            {
                Check(!shot.Feasible() && shot.LastFailReason.Contains("while passing"), shot.GetType().Name);
                shot.Use();
            }
            p.Shoot.ExecuteShot(false);
            Check(!p.isShooting && p.PendingPass == pass && (p.mobility, p.stamina) == resources,
                "rejected shots must preserve the pass and resources");
            pass.Refresh();
        }
        foreach (var shot in new ISkill[] { p.Shoot, p.ContestedShot, new ToughShotSkill(p) })
        {
            p.StartTurnMobility(10);
            shot.Use();
            Check(p.isShooting, "shot should queue");
            var resources = (p.mobility, p.stamina);
            foreach (var pass in passes)
            {
                Check(!pass.Feasible(), "pending shot must exclude every pass");
                pass.Use(1);
            }
            Check(p.isShooting && !p.isPassing && (p.mobility, p.stamina) == resources,
                "rejected passes must preserve the shot and resources");
            shot.Refresh();
            p.Shoot.Refresh();
        }
    }

    private static void StealThenTurnover()
    {
        var shooter = Setup();
        var defender = Match.Players[1][0];
        int resolved = 0;
        shooter.OnShotResolved.Attach(_ => resolved++);
        var tough = new ToughShotSkill(shooter);
        shooter.AddCustomSkill(nameof(ToughShotSkill), tough);
        tough.Use();
        Check(shooter.isShooting && shooter.shooting.GetModifiedValue(ShootSkill.PhaseShotRoll) == 2,
            "custom shot should install its modifier");
        Match.Proceed();
        Match.ResolveStealAttempt(defender, shooter);
        Check(Match.currentOffenseSide == 1 && !shooter.isShooting, "steal must cancel the shot immediately");
        Check(shooter.shooting.GetModifiedValue(ShootSkill.PhaseShotRoll) == 3 &&
              shooter.vertical.GetModifiedValue(ShootSkill.PhaseBlockContest) == 2, "shot modifiers must expire");
        var handler = Match.Players[1].Single(p => p.hasBall);
        var turnover = new OutOfBoundsPass(handler);
        turnover.Use(1);
        Check(handler.PendingPass == turnover, "new possession should allow a pass");
        Match.Proceed();
        Match.Proceed();
        Check(Match.currentOffenseSide == 0 && resolved == 0, "turnover must not revive a cancelled shot");
        Check(!handler.isPassing && handler.PendingPass == null && turnover.target == null, "clear pass target");
    }

    private static void PassOnlyResolution()
    {
        var handler = Setup();
        int resolved = 0;
        handler.OnShotResolved.Attach(_ => resolved++);
        new CompletedPass(handler).Use(1);
        Check(handler.isPassing, "a pass must be pending before injecting a conflicting shot");
        // Simulate an inconsistent old state to exercise the resolution guard independently.
        handler.isShooting = true;
        Match.Proceed();
        Match.Proceed();
        Check(Match.Players[0][1].hasBall && resolved == 0 && !handler.isShooting,
            "a pass and shot cannot both resolve");
    }

    public static int Run()
    {
        Match.SetInteraction(new TrainingInteraction("normal", new FixedSetupPolicy()));
        DiceManager.Instance.SetSeed(25);
        try
        {
            ExclusiveActions();
            StealThenTurnover();
            PassOnlyResolution();
            var handler = Setup();
            var pass = new PocketPassSkill(handler);
            pass.Use(1);
            Check(handler.PendingPass == pass, "pocket pass should queue");
            Match.StealBallDuringMove(Match.Players[1][0], handler);
            Check(!handler.isPassing && handler.PendingPass == null && pass.target == null,
                "movement steal must cancel the custom pass");
            Console.WriteLine("[PASS] Exclusive ball actions, custom skills and turnover cleanup");
            return 0;
        }
        finally
        {
            Match.SetInteraction(new ConsoleGameInteraction());
            DiceManager.Instance.SetSeed(null);
        }
    }
}
