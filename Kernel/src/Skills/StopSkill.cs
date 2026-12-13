using System;
using System.Collections.Generic;

namespace BoardGame;

public class StopSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 1f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    // 规则书4.3：进攻球员消耗1行动力，防守球员消耗2行动力
    private float CurrentBaseCost =>
        _player.side == MatchManager.Instance.currentOffenseSide ? 1f : 2f;

    internal StopSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (_player.speedUpMarker == null)
        {
            LastFailReason = _player.name + " has no speed-up marker to clear";
            return false;
        }
        MobilityCost.Value = CurrentBaseCost;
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
        if(args.Length != 0) return;
        _player.ClearSpeedUpMarker();
        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(1);
        _player.OnStop.Invoke();
    }

    public void Refresh() { }
}
