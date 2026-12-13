using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 找节奏技能：消耗3行动力，不立即投篮。
/// 从现在到本回合结束，所有投篮的命中难度检定阶段（ShootSkill.PhaseShotRoll）投篮属性 +1。
/// 用一个 ContextualAttributeModifier 按阶段 message 生效，
/// 修饰器在本技能 Refresh() 时从 shooting 上清除（谁挂谁清理原则）。
/// </summary>
public class FindRhythmSkill : ISkill
{
    private readonly Player _player;
    private AttributeModifier<int>? _modifier;

    public float BaseMobilityCost { get; } = 2f; // 规则书5.5节奏投篮：消耗2点行动力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public FindRhythmSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (_player.mobility < MobilityCost.GetModifiedValue())
        {
            LastFailReason = _player.name + " insufficient mobility to find rhythm";
            return false;
        }
        LastFailReason = "";
        return true;
    }

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 0) return;

        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(1);

        // 保存引用，Refresh时自己Remove
        var modifier = new ContextualAttributeModifier<int>(
            "Find rhythm: +1 on shot roll this turn", 0);
        modifier.SetContextValue(ShootSkill.PhaseShotRoll, +1);
        _modifier = modifier;
        _player.Shoot.AttachModifier(_modifier);

        // 不调用 ExecuteShot —— 只给后续投篮加修饰，不立刻投
    }

    public void Refresh()
    {
        // 按用户要求：FindRhythmSkill 自己 Refresh 时清空修饰器，不再依赖 ShootSkill
        if (_modifier != null)
        {
            _player.shooting.RemoveModifier(_modifier);
            _modifier = null;
        }
    }
}
