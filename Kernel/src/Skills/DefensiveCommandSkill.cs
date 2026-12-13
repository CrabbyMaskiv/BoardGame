using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 防守指挥（规则书5.3 Draymond）：消耗2点行动力，
/// 本回合所有队友切换对位球员的行动力花费-1（以限时buff形式挂载到各队友身上）。
/// </summary>
public class DefensiveCommandSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 2f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public DefensiveCommandSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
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

        foreach (var teammate in MatchManager.Instance.Players[_player.side])
        {
            if (teammate == null || teammate == _player) continue;
            teammate.AddBuff(new BoardGame.Buffs.MatchupDiscountBuff(), 1);
        }
        Console.WriteLine($"{_player.name} directs defense: teammates' matchup switch cost -1 this turn");
    }

    public void Refresh() { }
}
