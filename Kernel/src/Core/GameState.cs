namespace BoardGame;

/// <summary>比赛进行中的可变状态，不包含终端交互或规则结算。</summary>
public sealed class GameState
{
    public Player[][] Players { get; } = { new Player[5], new Player[5] };
    public int[] Score { get; } = new int[2];
    public int CurrentOffenseSide { get; set; }
    public int CurrentTurnSide { get; set; }
    public int ShotClock { get; set; }
}
