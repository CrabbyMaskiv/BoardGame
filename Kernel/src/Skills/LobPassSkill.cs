using System;

namespace BoardGame;

/// <summary>
/// 高吊传球（规则书5.6 LeBron）：消耗3点行动力进行传球（不耗体力），
/// 与传球目标5英尺外的防守者进行抢断拼点时，其横移能力-3。
/// </summary>
public class LobPassSkill : PassSkill
{
    public new float BaseMobilityCost => 3f;

    public LobPassSkill(Player player) : base(player)
    {
        MobilityCost.Value = 3f;
    }

    /// <summary>距离传球目标超过5英尺的防守者，横移-3。</summary>
    protected override AttributeModifier<int>? GetDefenderPenalty(Player defender)
    {
        if (target == null) return null;
        if (Vector.Distance(defender.transform.position, target.transform.position) > 5f)
            return new AttributeModifier<int>("Lob pass: lateral -3", -3);
        return null;
    }
}
