namespace BoardGame;

public enum TurnStep
{
    OffenseAction,
    ResolveDefenseAction
}

/// <summary>只负责确定回合阶段与切换行动方，不依赖角色、规则或终端。</summary>
public sealed class TurnEngine
{
    public TurnStep GetCurrentStep(GameState state)
    {
        return state.CurrentTurnSide == state.CurrentOffenseSide
            ? TurnStep.OffenseAction
            : TurnStep.ResolveDefenseAction;
    }

    public void CompleteStep(GameState state)
    {
        state.CurrentTurnSide = 1 - state.CurrentTurnSide;
    }
}
