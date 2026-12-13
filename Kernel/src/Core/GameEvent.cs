namespace BoardGame;

public abstract record GameEvent;

public sealed record ScoreChangedEvent(int Team, int Points, int TeamAScore, int TeamBScore) : GameEvent;
public sealed record PossessionChangedEvent(int OffenseTeam) : GameEvent;
public sealed record ShotClockChangedEvent(int Seconds) : GameEvent;
public sealed record OffenseStartedEvent(int OffenseTeam, bool IsFastBreak, int ShotClock) : GameEvent;
