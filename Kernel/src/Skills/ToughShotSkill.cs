using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 高难度投篮（规则书5.7 Kyrie / 5.9 JR Smith）：消耗3点行动力和2点体力进行投篮。
/// 判定是否被封盖时摸高属性+2；判定是否命中时投篮属性-1。
/// 修饰器持续到本回合结束（技能Refresh时移除）。
/// </summary>
public class ToughShotSkill : ISkill
{
    private readonly Player _player;
    private ContextualAttributeModifier<int>? _verticalMod;
    private ContextualAttributeModifier<int>? _shootingMod;

    public float BaseMobilityCost { get; } = 3f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public ToughShotSkill(Player player)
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
            LastFailReason = _player.name + " insufficient mobility";
            return false;
        }
        if (_player.stamina < 2)
        {
            LastFailReason = _player.name + " insufficient stamina";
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
        _player.SpendStamina(2);

        _verticalMod = new ContextualAttributeModifier<int>("Tough shot: vertical +2 vs block", 0);
        _verticalMod.SetContextValue(ShootSkill.PhaseBlockContest, 2);
        _player.vertical.AddModifier(_verticalMod);

        _shootingMod = new ContextualAttributeModifier<int>("Tough shot: shooting -1 on shot roll", 0);
        _shootingMod.SetContextValue(ShootSkill.PhaseShotRoll, -1);
        _player.shooting.AddModifier(_shootingMod);

        // 投篮标记（资源已在本技能扣除，不重复扣）
        _player.Shoot.ExecuteShot(spendDefaultResources: false, source: this);
    }

    public void Refresh()
    {
        if (_verticalMod != null)
        {
            _player.vertical.RemoveModifier(_verticalMod);
            _verticalMod = null;
        }
        if (_shootingMod != null)
        {
            _player.shooting.RemoveModifier(_shootingMod);
            _shootingMod = null;
        }
    }
}
