using System;
using System.Collections.Generic;

namespace BoardGame;

public class StealSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 1f; // 规则书5.5切球妙手：消耗1点行动力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    internal StealSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (_player.side == MatchManager.Instance.currentOffenseSide)
        {
            LastFailReason = _player.name + " can only steal on defense";
            return false;
        }
        if (_player.matchup == null)
        {
            LastFailReason = _player.name + " has no matchup";
            return false;
        }
        if (!_player.matchup.hasBall)
        {
            LastFailReason = _player.matchup.name + " does not have the ball";
            return false;
        }
        if (_player.mobility < MobilityCost.GetModifiedValue())
        {
            LastFailReason = _player.name + " insufficient mobility";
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
        // 切球妙手不消耗体力（规则书5.5）
        // 抢断是即时结算技能，使用后立即判定
        MatchManager.Instance.ResolveStealAttempt(_player, _player.matchup);
    }

    public void Refresh()
    {
    }
}
