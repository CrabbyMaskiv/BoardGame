using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 引力（规则书5.1 Curry）：消耗1点体力和1点行动力，
/// 指定一名附近（15英尺内）的防守球员，进行投篮 vs 横移拼点，
/// 获胜则将该防守球员的对位人切换为自己。
/// </summary>
public class GravitySkill : ISkill
{
    /// <summary>"附近"的操作性定义（规则书未给数值）。</summary>
    public const float MaxTargetDistance = 15f;

    private readonly Player _player;

    public float BaseMobilityCost { get; } = 1f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters => new[]
    {
        new SkillParameter { Name = "defender", Pattern = BuildDefenderPattern(), Note = "opponent index, must be within 15 ft" }
    };

    public GravitySkill(Player player)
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
        if (_player.stamina < 1)
        {
            LastFailReason = _player.name + " insufficient stamina";
            return false;
        }
        if (NearDefenderIndices().Count == 0)
        {
            LastFailReason = _player.name + " has no defender within " + MaxTargetDistance + " ft for gravity";
            return false;
        }
        LastFailReason = "";
        return true;
    }

    /// <summary>args[0]：目标防守球员在其球队中的0-based序号（字符串，由CommandDispatcher传入）。</summary>
    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 1) return;
        if (!int.TryParse(Convert.ToString(args[0]), out int index)) return;

        var opponents = MatchManager.Instance.Players[1 - _player.side];
        if (index < 0 || index >= opponents.Length || opponents[index] == null)
        {
            Console.WriteLine($"Gravity: invalid defender index {index}");
            return;
        }
        var defender = opponents[index];

        float distance = Vector.Distance(_player.transform.position, defender.transform.position);
        if (distance > MaxTargetDistance)
        {
            Console.WriteLine($"{defender.name} is too far away ({distance:F1} ft > {MaxTargetDistance} ft) for gravity");
            return;
        }

        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(1);

        Console.WriteLine($"{_player.name} uses gravity on {defender.name}...");
        var result = _player.MakeContest(defender, EAbility.Shooting, EAbility.Lateral);
        if (result == ContestResult.Success || result == ContestResult.CriticalSuccess)
        {
            defender.matchup = _player;
            Console.WriteLine($"{defender.name} now defends {_player.name}");
        }
        else
        {
            Console.WriteLine($"{_player.name} fails to attract {defender.name}, no effect");
        }
    }

    public void Refresh() { }

    private string BuildDefenderPattern()
    {
        var near = NearDefenderIndices();
        return near.Count == 0 ? "(none within 15 ft)" : "(" + string.Join("|", near) + ")";
    }

    /// <summary>15 英尺内对方球员序号，即 gravity 的有效目标集合（为空则技能不可行）。</summary>
    private List<int> NearDefenderIndices()
    {
        var opponents = MatchManager.Instance.Players[1 - _player.side];
        var near = new List<int>();
        for (int k = 0; k < opponents.Length; k++)
        {
            if (opponents[k] != null &&
                Vector.Distance(_player.transform.position, opponents[k].transform.position) <= MaxTargetDistance)
                near.Add(k);
        }
        return near;
    }
}
