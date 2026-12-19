using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// Each use adds +1 to shot rolls until the end of the turn without declaring a shot.
/// </summary>
public class FindRhythmSkill : ISkill
{
    private readonly Player _player;
    private readonly List<AttributeModifier<int>> _turnModifiers = new();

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

        var modifier = new ContextualAttributeModifier<int>(
            "Find rhythm: +1 on shot roll this turn", 0);
        modifier.SetContextValue(ShootSkill.PhaseShotRoll, +1);
        _player.Shoot.AttachModifier(modifier);
        _turnModifiers.Add(modifier);
    }

    public void Refresh()
    {
        foreach (var modifier in _turnModifiers)
            _player.shooting.RemoveModifier(modifier);
        _turnModifiers.Clear();
    }
}
