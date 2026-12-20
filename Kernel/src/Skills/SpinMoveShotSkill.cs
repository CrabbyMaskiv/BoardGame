using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 转身终结（规则书5.6 LeBron）：消耗2点行动力、3点体力，
/// 向两侧任意方向移动5英尺投篮，移动目标必须距篮筐不超过5英尺；
/// 附近防守自己的球员进行对抗 vs 对抗拼点，获胜则对方获得3点失衡。
/// </summary>
public class SpinMoveShotSkill : ISkill
{
    /// <summary>"附近"防守者的操作性定义：5英尺内。</summary>
    public const float ContestRange = 5f;

    private readonly Player _player;

    public float BaseMobilityCost { get; } = 2f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = new[]
    {
        new SkillParameter { Name = "angle", Pattern = "[0-6.2832]", Note = "direction angle in radians" }
    };

    public SpinMoveShotSkill(Player player)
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

    /// <summary>args[0]：侧向移动方向的角度。</summary>
    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 1) return;
        if (!float.TryParse(Convert.ToString(args[0]), out float angle)) return;

        // 移动目标必须距篮筐不超过5英尺
        var basket = MatchManager.Instance.GetBasketPosition(_player.side);
        Vector newPos = _player.transform.position + Vector.FromAngle(angle) * 5f;
        if (Vector.Distance(newPos, basket) > ContestRange)
        {
            Console.WriteLine($"{_player.name}'s spin destination must be within 5 ft of the basket");
            return;
        }

        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(3);

        newPos.x = Math.Clamp(newPos.x, MoveSkill.leftBoundary, MoveSkill.rightBoundary);
        newPos.y = Math.Clamp(newPos.y, MoveSkill.bottomBoundary, MoveSkill.topBoundary);
        _player.transform.position = newPos;
        Console.WriteLine($"{_player.name} spins 5 ft toward the basket");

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
