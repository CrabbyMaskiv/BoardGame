using System;

namespace BoardGame.TrainingBridge;

/// <summary>Uses a training setup policy for non-interactive matches.</summary>
public sealed class TrainingInteraction : IGameInteraction, IMatchSetupPolicy
{
    private readonly string offenseMode;
    private readonly IMatchSetupPolicy setup;
    public int SelectJumper(MatchManager match, int side) => setup.SelectJumper(match, side);
    public Player SetupHalfCourt(MatchManager match) => setup.SetupHalfCourt(match);
    public void SetupTransitionDefense(MatchManager match) => setup.SetupTransitionDefense(match);
    public TrainingInteraction(string offenseMode, IMatchSetupPolicy setup)
    {
        this.offenseMode = offenseMode;
        this.setup = setup;
    }

    public string Prompt(string message)
    {
        if (message.StartsWith("Start offense:", StringComparison.Ordinal))
            return offenseMode == "fast" ? "f" : "n";
        if (message.StartsWith("Initial offense uses normal setup", StringComparison.Ordinal)
            || message.StartsWith("Team A - select player number", StringComparison.Ordinal)
            || message.StartsWith("Team B - select player number", StringComparison.Ordinal)
            || message.StartsWith("Select ball handler number", StringComparison.Ordinal)
            || message.Contains(" - X coordinate [default:")
            || message.Contains(" - Y coordinate [default:")
            || message.Contains(" - matchup opponent number"))
            return "";
        throw new InvalidOperationException($"Unsupported training prompt: {message}");
    }

    public void Write(string message) => Console.Error.Write(message);
    public void WriteLine(string message) => Console.Error.WriteLine(message);
}
