using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 背身终结（规则书5.8 Kevin Love）：【需要背身模式】仅在距篮筐5英尺内可用。
/// 消耗2点行动力1点体力投篮。封盖拼点摸高+2，命中检定投篮-1。释放后取消背身模式。
/// </summary>
public class PostUpFinishSkill : ISkill
{
    public const float Range = 5f;

    private readonly Player _player;
    private ContextualAttributeModifier<int>? _verticalMod;
    private ContextualAttributeModifier<int>? _shootingMod;

    public float BaseMobilityCost { get; } = 2f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public PostUpFinishSkill(Player player)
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
        if (_player.GetBuff<PostUpModeBuff>() == null)
        {
            LastFailReason = _player.name + " needs post-up mode";
            return false;
        }
        var basket = MatchManager.Instance.GetBasketPosition(_player.side);
        if (Vector.Distance(_player.transform.position, basket) > Range)
        {
            LastFailReason = _player.name + " must be within 5 ft of the basket";
            return false;
        }
        if (_player.mobility < MobilityCost.GetModifiedValue())
        {
            LastFailReason = _player.name + " insufficient mobility";
            return false;
        }
        if (_player.stamina < 1)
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
        _player.SpendStamina(1);

        // 释放后取消背身模式
        var mode = _player.GetBuff<PostUpModeBuff>();
        if (mode != null) _player.RemoveBuff(mode);

        _verticalMod = new ContextualAttributeModifier<int>("Post-up finish: vertical +2 vs block", 0);
        _verticalMod.SetContextValue(ShootSkill.PhaseBlockContest, 2);
        _player.vertical.AddModifier(_verticalMod);

        _shootingMod = new ContextualAttributeModifier<int>("Post-up finish: shooting -1 on shot roll", 0);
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
