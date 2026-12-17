using System;
using System.Collections.Generic;

namespace BoardGame;

public class AccelerateSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 1f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = new[]
    {
        new SkillParameter { Name = "angle", Pattern = "[0-6.2832]", Note = "direction angle in radians" }
    };

    // 规则书4.3：进攻球员消耗1行动力，防守球员消耗2行动力
    private float CurrentBaseCost =>
        _player.side == MatchManager.Instance.currentOffenseSide ? 1f : 2f;

    internal AccelerateSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        MobilityCost.Value = CurrentBaseCost;
        if (_player.speedUpMarker != null)
        {
            LastFailReason = _player.name + " is already accelerated";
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
        if (args.Length != 1) return;
        float angle = Convert.ToSingle(args[0]);
        _player.SetSpeedUpMarker(angle);
        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(1);
        _player.OnAccelerate.Invoke(angle);
    }

    public void Refresh() { }
}
