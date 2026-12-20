using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 背身跳投（规则书5.6 LeBron）：【需要背身模式】消耗3点行动力2点体力，
/// 向后方移动3英尺并投篮。封盖拼点中摸高+2，命中检定中投篮-1。
/// 释放后取消背身模式。修饰器持续到本回合结束（技能Refresh时移除）。
/// </summary>
public class PostUpFadeSkill : ISkill
{
    private readonly Player _player;
    private ContextualAttributeModifier<int>? _verticalMod;
    private ContextualAttributeModifier<int>? _shootingMod;

    public float BaseMobilityCost { get; } = 3f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public PostUpFadeSkill(Player player)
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

        // 释放后取消背身模式
        var mode = _player.GetBuff<PostUpModeBuff>();
        if (mode != null) _player.RemoveBuff(mode);

        // 向后方（背对篮筐）移动3英尺
        var basket = MatchManager.Instance.GetBasketPosition(_player.side);
        var diff = _player.transform.position - basket;
        float awayAngle = MathF.Atan2(diff.y, diff.x);
        Vector newPos = _player.transform.position + Vector.FromAngle(awayAngle) * 3f;
        newPos.x = Math.Clamp(newPos.x, MoveSkill.leftBoundary, MoveSkill.rightBoundary);
        newPos.y = Math.Clamp(newPos.y, MoveSkill.bottomBoundary, MoveSkill.topBoundary);
        _player.transform.position = newPos;

        // 阶段修饰器：封盖拼点摸高+2，命中检定投篮-1
        _verticalMod = new ContextualAttributeModifier<int>("Post-up fade: vertical +2 vs block", 0);
        _verticalMod.SetContextValue(ShootSkill.PhaseBlockContest, 2);
        _player.vertical.AddModifier(_verticalMod);

        _shootingMod = new ContextualAttributeModifier<int>("Post-up fade: shooting -1 on shot roll", 0);
        _shootingMod.SetContextValue(ShootSkill.PhaseShotRoll, -1);
        _player.shooting.AddModifier(_shootingMod);

        // 投篮标记（资源已在本技能扣除，不重复扣）
        _player.Shoot.ExecuteShot(spendDefaultResources: false, source: this);
    }

    public void Refresh()
    {
        // 修饰器只持续到本回合结束（谁挂谁清理）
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
