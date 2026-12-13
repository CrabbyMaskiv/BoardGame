namespace BoardGame;

/// <summary>Optional non-interactive setup policy; regular in-turn actions remain agent decisions.</summary>
public interface IMatchSetupPolicy
{
    int SelectJumper(MatchManager match, int side);
    Player SetupHalfCourt(MatchManager match);
    void SetupTransitionDefense(MatchManager match);
}
