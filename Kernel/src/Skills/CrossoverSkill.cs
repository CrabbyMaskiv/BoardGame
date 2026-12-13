using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// Crossover（规则书5.4 Durant）：一种特殊的变向。消耗1点体力1点行动力，
/// 与所有防守自己的球员分别进行速度 vs 横移拼点。
/// 成功时对方获得与变向前加速标记方向相同的加速标记。
/// 需要有加速标记才能释放（本质是变向）。
/// </summary>
public class CrossoverSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 1f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = new[]
    {
        new SkillParameter { Name = "angle", Pattern = "[0-6.2832]", Note = "direction angle in radians" }
    };

    public CrossoverSkill(Player player)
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
        if (_player.speedUpMarker == null)
        {
            LastFailReason = _player.name + " needs a speed-up marker to crossover";
            return false;
        }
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
        LastFailReason = "";
        return true;
    }

    /// <summary>args[0]：变向后的新方向角度。</summary>
    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 1) return;
        if (!float.TryParse(Convert.ToString(args[0]), out float angle)) return;

        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(1);

        // 变向前方向：防守者获得的加速标记方向与此相同
        float preAngle = _player.speedUpMarker.angle;
        _player.SetSpeedUpMarker(angle);
        Console.WriteLine($"{_player.name} crosses over to direction {angle:F2}");

        foreach (var opponent in MatchManager.Instance.GetOpponents(_player))
        {
            if (opponent == null || opponent.matchup != _player) continue;

            var result = _player.MakeContest(opponent, EAbility.Speed, EAbility.Lateral);
            if (result == ContestResult.Success || result == ContestResult.CriticalSuccess)
            {
                opponent.SetSpeedUpMarker(preAngle);
                Console.WriteLine($"{opponent.name} is beaten, gets a speed-up marker in direction {preAngle:F2}");
            }
        }
    }

    public void Refresh() { }
}
