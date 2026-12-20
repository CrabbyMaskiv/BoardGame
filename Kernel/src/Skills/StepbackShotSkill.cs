using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 撤步跳投（规则书5.2 Klay）：消耗3点行动力、3点体力，
/// 向后方移动3英尺并投篮；如果附近有防守自己的球员，
/// 进行对抗 vs 对抗拼点，获胜则对方获得3点失衡。
/// </summary>
public class StepbackShotSkill : ISkill
{
    /// <summary>"附近"防守者的操作性定义：5英尺内。</summary>
    public const float ContestRange = 5f;

    private readonly Player _player;

    public float BaseMobilityCost { get; } = 3f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public StepbackShotSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (!_player.Shoot.CanShoot())
        {
            LastFailReason = _player.Shoot.LastFailReason;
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
        LastFailReason = "";
        return true;
    }

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 0) return;

        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(3);

        // 向后方（背对篮筐方向）移动3英尺，约束在球场边界内
        var basket = MatchManager.Instance.GetBasketPosition(_player.side);
        var diff = _player.transform.position - basket;
        float awayAngle = MathF.Atan2(diff.y, diff.x);
        Vector newPos = _player.transform.position + Vector.FromAngle(awayAngle) * 3f;
        newPos.x = Math.Clamp(newPos.x, MoveSkill.leftBoundary, MoveSkill.rightBoundary);
        newPos.y = Math.Clamp(newPos.y, MoveSkill.bottomBoundary, MoveSkill.topBoundary);
        _player.transform.position = newPos;
        Console.WriteLine($"{_player.name} steps back 3 ft");

        // 附近防守自己的球员：对抗 vs 对抗，获胜则对方获得3失衡
        foreach (var opponent in MatchManager.Instance.GetOpponents(_player))
        {
            if (opponent == null || opponent.matchup != _player) continue;
            if (Vector.Distance(opponent.transform.position, _player.transform.position) > ContestRange) continue;

            var result = _player.MakeContest(opponent, EAbility.Physicality, EAbility.Physicality);
            if (result == ContestResult.Success || result == ContestResult.CriticalSuccess)
            {
                opponent.AddOffBalance(3);
                Console.WriteLine($"{opponent.name} gets 3 off-balance!");
            }
        }

        // 投篮标记（资源已在本技能扣除，不重复扣）
        _player.Shoot.ExecuteShot(spendDefaultResources: false, source: this);
    }

    public void Refresh() { }
}
