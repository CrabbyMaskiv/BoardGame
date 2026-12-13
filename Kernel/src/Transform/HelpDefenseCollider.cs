using System;

namespace BoardGame;

/// <summary>
/// 协防碰撞体（规则书5.3 Draymond / 5.5 Iguodala·防守重心·协防）：
/// 不需要对位人为持球者即可生效——任何持球者经过附近时，
/// 与持球者进行横移 vs 控球拼点。大成功=抢断，普通成功=持球者停止移动并失去加速标记，
/// 失败=不影响（由MoveSkill统一处理三档结果）。
/// </summary>
public class HelpDefenseCollider : BoxCollider
{
    public HelpDefenseCollider(Player owner, float width, float length)
        : base(owner, width, length)
    {
        SelfStaminaCost = 0;
        OtherStaminaCost = 0;
    }

    public override bool IsAffecting(Player other)
    {
        var result = Contest(other);
        return result == ContestResult.Success || result == ContestResult.CriticalSuccess;
    }

    public override ContestResult Contest(Player other)
    {
        if (!other.hasBall) return ContestResult.Failure;
        return owner.MakeContestWithDefenseFocusPenalty(other, EAbility.Lateral, EAbility.Handling);
    }
}
