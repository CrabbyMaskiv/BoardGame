using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 强硬要位（规则书5.8 Kevin Love·背身）：消耗2点体力，
/// 本回合的速度能力获得等同于对抗能力的修正值。修饰器在技能Refresh（回合结束）时移除。
/// </summary>
public class DeepSealSkill : ISkill
{
    private readonly Player _player;
    private AttributeModifier<int>? _speedMod;

    public float BaseMobilityCost { get; } = 0f; // 规则书只写消耗2体力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public DeepSealSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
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

        _player.SpendStamina(2);

        _speedMod = new AttributeModifier<int>("Deep seal: speed += physicality", _player.physicality.GetModifiedValue());
        _player.speed.AddModifier(_speedMod);
        Console.WriteLine($"{_player.name} seals deep: speed +{_speedMod.value} this turn");
    }

    public void Refresh()
    {
        if (_speedMod != null)
        {
            _player.speed.RemoveModifier(_speedMod);
            _speedMod = null;
        }
    }
}
