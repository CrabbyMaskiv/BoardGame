using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 小打大（规则书5.1 Curry）：【每回合仅能释放一次】指定一名防守自己的球员，
/// 与之进行控球 vs 横移拼点。成功（含大成功）时对方获得-1横移能力，持续一回合。
/// </summary>
public class SmallBigSkill : ISkill
{
    private readonly Player _player;
    private bool _usedThisTurn;

    public float BaseMobilityCost { get; } = 0f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters => new[]
    {
        new SkillParameter { Name = "defender", Pattern = BuildDefenderPattern(), Note = "opponent index, must be guarding you" }
    };

    public SmallBigSkill(Player player)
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
        if (_usedThisTurn)
        {
            LastFailReason = _player.name + " already used small-big this turn";
            return false;
        }
        if (GuardingDefenderIndices().Count == 0)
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
        if (args.Length != 1) return;
        if (!int.TryParse(Convert.ToString(args[0]), out int index)) return;

        var opponents = MatchManager.Instance.Players[1 - _player.side];
        if (index < 0 || index >= opponents.Length || opponents[index] == null || opponents[index].matchup != _player)
        {
            Console.WriteLine($"Small-big: invalid defender index {index} (must be a defender guarding you)");
            return;
        }

        _usedThisTurn = true;
        var defender = opponents[index];
        Console.WriteLine($"{_player.name} attacks {defender.name} one-on-one...");
        var result = _player.MakeContest(defender, EAbility.Handling, EAbility.Lateral);
        if (result == ContestResult.Success || result == ContestResult.CriticalSuccess)
        {
            defender.AddBuff(new BoardGame.Buffs.SmallBigDebuffBuff(), 1);
            Console.WriteLine($"{defender.name} gets -1 lateral for 1 turn");
        }
        else
        {
            Console.WriteLine($"{_player.name} fails to shake {defender.name}");
        }
    }

    public void Refresh()
    {
        _usedThisTurn = false;
    }

    private string BuildDefenderPattern()
    {
        var indices = GuardingDefenderIndices();
        return indices.Count == 0 ? "(none)" : "(" + string.Join("|", indices) + ")";
    }

    /// <summary>正在对位防守自己的对方球员序号（为空则技能不可行）。</summary>
    private List<int> GuardingDefenderIndices()
    {
        var opponents = MatchManager.Instance.Players[1 - _player.side];
        var indices = new List<int>();
        for (int k = 0; k < opponents.Length; k++)
            if (opponents[k] != null && opponents[k].matchup == _player)
                indices.Add(k);
        return indices;
    }
}
