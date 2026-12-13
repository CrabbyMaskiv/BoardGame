using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 脚踝终结者（规则书5.1 Curry / 5.7 Kyrie）：消耗3点体力和3点行动力，
/// 与所有防守自己的球员分别进行控球 vs 横移拼点。该拼点中控球属性获得等同于投篮属性的修正值。
/// 普通成功时防守球员获得1~3失衡（等概率随机），大成功时防守球员获得5失衡。
/// </summary>
public class AnkleBreakerSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 3f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public AnkleBreakerSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (!_player.hasBall)
        {
            LastFailReason = _player.name + " does not have the ball";
            return false;
        }
        if (_player.mobility < MobilityCost.GetModifiedValue())
        {
            LastFailReason = _player.name + " insufficient mobility";
            return false;
        }
        if (_player.stamina < 3)
        {
            LastFailReason = _player.name + " insufficient stamina";
            return false;
        }
        if (GuardingDefenders().Count == 0)
        {
            LastFailReason = _player.name + " is not being defended by anyone";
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
        _player.SpendStamina(3);

        // 拼点期间控球属性获得等同于投篮属性的修正值（规则书5.1/5.7），全部拼点结束后移除
        var handlingMod = new AttributeModifier<int>("Ankle breaker: handling += shooting", _player.shooting.GetModifiedValue());
        _player.handling.AddModifier(handlingMod);
        try
        {
            foreach (var defender in GuardingDefenders())
            {
                Console.WriteLine($"{_player.name} breaks ankles on {defender.name}...");
                var result = _player.MakeContest(defender, EAbility.Handling, EAbility.Lateral);
                if (result == ContestResult.CriticalSuccess)
                {
                    defender.AddOffBalance(5);
                    Console.WriteLine($"{defender.name} gets 5 off-balance!");
                }
                else if (result == ContestResult.Success)
                {
                    int offBalance = DiceManager.Instance.Roll(3);
                    defender.AddOffBalance(offBalance);
                    Console.WriteLine($"{defender.name} gets {offBalance} off-balance");
                }
                else
                {
                    Console.WriteLine($"{defender.name} stays in front, no effect");
                }
            }
        }
        finally
        {
            _player.handling.RemoveModifier(handlingMod);
        }
    }

    public void Refresh() { }

    /// <summary>正在对位防守自己的对方球员。</summary>
    private List<Player> GuardingDefenders()
    {
        var opponents = MatchManager.Instance.Players[1 - _player.side];
        var defenders = new List<Player>();
        for (int k = 0; k < opponents.Length; k++)
            if (opponents[k] != null && opponents[k].matchup == _player)
                defenders.Add(opponents[k]);
        return defenders;
    }
}
