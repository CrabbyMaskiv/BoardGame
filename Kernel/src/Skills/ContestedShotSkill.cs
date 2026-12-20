using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 高难度对抗投篮：消耗5行动力。
/// - 封盖拼点阶段（ShootSkill.PhaseBlockContest）：投篮属性 +2
/// - 命中难度阶段（ShootSkill.PhaseShotRoll）：投篮属性 -2
/// 用一个 ContextualAttributeModifier 按检定阶段 message 自行决定生效值，
/// 生命周期由本技能自己的 Refresh() 负责从 shooting 移除。
/// </summary>
public class ContestedShotSkill : ISkill
{
    private readonly Player _player;
    private AttributeModifier<int>? _modifier;

    public float BaseMobilityCost { get; } = 5f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    internal ContestedShotSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (!_player.Shoot.CanShoot())
        {
            LastFailReason = _player.Shoot.LastFailReason;
            return false;
        }
        if (_player.mobility < MobilityCost.GetModifiedValue())
        {
            LastFailReason = _player.name + " insufficient mobility for contested shot";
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

        // 一个修饰器按阶段生效：拼点阶段 +2，命中阶段 -2，其余阶段不生效（默认0）
        // 生命周期由自己的 Refresh() 管理
        var modifier = new ContextualAttributeModifier<int>(
            "Contested shot: +2 vs block contest, -2 on shot roll", 0);
        modifier.SetContextValue(ShootSkill.PhaseBlockContest, +2);
        modifier.SetContextValue(ShootSkill.PhaseShotRoll, -2);
        _modifier = modifier;
        _player.Shoot.AttachModifier(_modifier);

        // 标记本次投篮（修饰器已挂到shooting上，Resolve时按阶段message自动生效）
        _player.Shoot.ExecuteShot(spendDefaultResources: false, source: this);
    }

    public void Refresh()
    {
        // 谁挂谁清理：从 shooting 上 Remove 自己注册的修饰器
        if (_modifier != null)
        {
            _player.shooting.RemoveModifier(_modifier);
            _modifier = null;
        }
    }
}
