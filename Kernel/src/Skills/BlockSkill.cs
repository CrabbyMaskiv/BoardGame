using System;
using System.Collections.Generic;

namespace BoardGame;

public class BlockSkill : ISkill
{
    private readonly Player _player;
    public int blockEffect;
    public float blockRange;

    public float BaseMobilityCost { get; } = 1f; // 规则书4.3.1：封盖消耗1点行动力、1点体力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    internal BlockSkill(Player player, int blockEffect = -1, float blockRange = 8f)
    {
        _player = player;
        this.blockEffect = blockEffect;
        this.blockRange = blockRange;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    internal bool InRange(Player? target) => target != null &&
        Vector.Distance(_player.transform.position, target.transform.position) <= blockRange;

    public bool Feasible()
    {
        if (_player.side == MatchManager.Instance.currentOffenseSide)
        {
            LastFailReason = _player.name + " cannot block while on offense";
            return false;
        }
        if (_player.isBlocking)
        {
            LastFailReason = _player.name + " is already blocking";
            return false;
        }
        if (!InRange(_player.matchup))
        {
            LastFailReason = $"{_player.name} needs a matchup within {blockRange} feet to block";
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

    /// <summary>
    /// 封盖距离惩罚：3 英尺内不罚；每超出 3 英尺后的每 3 英尺额外 -1。
    /// 例如 3.1--6 英尺为 -1，6.1--9 英尺为 -2。
    /// </summary>
    public static int GetDistancePenalty(float distance)
    {
        const float noPenaltyRange = 3f;
        const float penaltyStep = 3f;
        return distance <= noPenaltyRange
            ? 0
            : -(int)MathF.Ceiling((distance - noPenaltyRange) / penaltyStep);
    }

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if(args.Length != 0) return;
        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(1);
        _player.SetBlocking(true);
    }

    public void Refresh() {
        _player.SetBlocking(false);
    }
}
