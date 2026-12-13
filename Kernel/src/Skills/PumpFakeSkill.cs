using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 投篮假动作（规则书5.2 Klay / 5.8 Love）：【合球】消耗1点行动力，
/// 与防守自己的球员进行投篮 vs 摸高拼点，获胜则对方获得1~3点失衡（等概率随机）。不真的投篮。
/// </summary>
public class PumpFakeSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 1f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public PumpFakeSkill(Player player)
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
        LastFailReason = "";
        return true;
    }

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 0) return;

        _player.SpendMobility(MobilityCost.GetModifiedValue());

        foreach (var opponent in MatchManager.Instance.GetOpponents(_player))
        {
            if (opponent == null || opponent.matchup != _player) continue;

            Console.WriteLine($"{_player.name} pump fakes against {opponent.name}...");
            var result = _player.MakeContest(opponent, EAbility.Shooting, EAbility.Vertical);
            if (result == ContestResult.Success || result == ContestResult.CriticalSuccess)
            {
                int offBalance = DiceManager.Instance.Roll(3);
                opponent.AddOffBalance(offBalance);
                Console.WriteLine($"{opponent.name} bites on the fake, gets {offBalance} off-balance!");
            }
            else
            {
                Console.WriteLine($"{opponent.name} does not bite, no effect");
            }
        }
    }

    public void Refresh() { }
}
