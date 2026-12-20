using System;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace BoardGame.TrainingBridge;

public static class Protocol
{
    public const int Version = 1;
    public static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
    };
}

public sealed class Request
{
    public long RequestId { get; set; }
    public string Command { get; set; } = "";
    public int? Seed { get; set; }
    public TrainingConfig? Config { get; set; }
    public JsonElement Action { get; set; }
}

public sealed class TrainingConfig
{
    public string?[][] Rosters { get; set; } = new string?[][] { new string?[5], new string?[5] };
    public int TargetScore { get; set; } = 21;
    public int MaxSteps { get; set; } = 2000;
    public int? MaxActionsPerPhase { get; set; }
    public int? MaxGameSeconds { get; set; }
    public double? WinRewardHalfLifeSeconds { get; set; }
    public bool TimeoutScorePaceReward { get; set; }
    public string OffenseMode { get; set; } = "normal";
    public bool RandomizeSetup { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool LearnedSetup { get; set; }
    public bool IncludeShotEstimates { get; set; }

    public void Validate()
    {
        if (TargetScore < 1 || MaxSteps < 1) throw new ArgumentException("Limits must be positive");
        if (MaxActionsPerPhase is <= 0) throw new ArgumentException("max_actions_per_phase must be positive");
        if (MaxGameSeconds is <= 0) throw new ArgumentException("max_game_seconds must be positive");
        if (WinRewardHalfLifeSeconds is double halfLife &&
            (!double.IsFinite(halfLife) || halfLife <= 0 || MaxGameSeconds == null))
            throw new ArgumentException("win_reward_half_life_seconds requires a positive finite half-life and max_game_seconds");
        if (TimeoutScorePaceReward && WinRewardHalfLifeSeconds == null)
            throw new ArgumentException("timeout_score_pace_reward requires a timed win reward");
        if (OffenseMode != "normal" && OffenseMode != "fast")
            throw new ArgumentException("offense_mode must be normal or fast");
        if (Rosters == null || Rosters.Length != 2)
            throw new ArgumentException("rosters must contain two teams");
        foreach (var team in Rosters)
        {
            if (LearnedSetup && team?.Length != 5)
                throw new ArgumentException("Learned setup requires two five-player rosters");
            if (team == null || team.Length < 1 || team.Length > 5)
                throw new ArgumentException("Each roster must contain 1 to 5 players");
            foreach (var path in team)
                if (!string.IsNullOrWhiteSpace(path) && !System.IO.File.Exists(path))
                    throw new ArgumentException($"Player config not found: {path}");
        }
    }
}

public sealed class InvalidActionException : Exception
{
    public InvalidActionException(string message) : base(message) { }
}
