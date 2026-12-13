using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 背身对抗（规则书5.6 LeBron）：【需要背身模式】只有一名防守者防守自己时，
/// 指定向前方向，消耗3点行动力2点体力；防守者获得3失衡并扣2体力，
/// 随后对抗 vs 对抗拼点：成功则自己与防守者向该方向移动3英尺，失败无影响。
/// 任一方移动路径上有其它球员时不能释放。
/// </summary>
public class PostUpBruiseSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 3f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = new[]
    {
        new SkillParameter { Name = "angle", Pattern = "[0-6.2832]", Note = "direction angle in radians" }
    };

    public PostUpBruiseSkill(Player player)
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
        if (_player.GetBuff<PostUpModeBuff>() == null)
        {
            LastFailReason = _player.name + " needs post-up mode";
            return false;
        }
        if (GetSingleDefender() == null)
        {
            LastFailReason = _player.name + " needs exactly one defender guarding him";
            return false;
        }
        if (_player.mobility < MobilityCost.GetModifiedValue())
        {
            LastFailReason = _player.name + " insufficient mobility";
            return false;
        }
        if (_player.stamina < 2)
        {
            LastFailReason = _player.name + " insufficient stamina";
            return false;
        }
        LastFailReason = "";
        return true;
    }

    /// <summary>正在防守自己的唯一一名球员；不是恰好一名时返回null。</summary>
    private Player? GetSingleDefender()
    {
        Player? found = null;
        foreach (var opponent in MatchManager.Instance.GetOpponents(_player))
        {
            if (opponent == null || opponent.matchup != _player) continue;
            if (found != null) return null; // 多于一名
            found = opponent;
        }
        return found;
    }

    /// <summary>args[0]：向前方向的角度。</summary>
    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 1) return;
        if (!float.TryParse(Convert.ToString(args[0]), out float angle)) return;

        var defender = GetSingleDefender();
        Vector dir = Vector.FromAngle(angle);

        // 路径检查：自己与防守者向该方向3英尺的路径上不能有其它球员
        if (!PathClear(_player.transform.position, dir, defender) || !PathClear(defender.transform.position, dir, _player))
        {
            Console.WriteLine("Path is blocked by other players, cannot use post-up bruiser");
            return;
        }

        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(2);

        defender.AddOffBalance(3);
        defender.SpendStamina(2);
        Console.WriteLine($"{_player.name} backs down {defender.name}: defender gets 3 off-balance and -2 stamina");

        var result = _player.MakeContest(defender, EAbility.Physicality, EAbility.Physicality);
        if (result == ContestResult.Success || result == ContestResult.CriticalSuccess)
        {
            MovePlayer(_player, dir, 3f);
            MovePlayer(defender, dir, 3f);
            Console.WriteLine($"{_player.name} and {defender.name} move 3 ft in direction {angle:F2}");
        }
        else
        {
            Console.WriteLine($"{_player.name} fails to move {defender.name}, no movement");
        }
    }

    private bool PathClear(Vector start, Vector dir, Player excluded)
    {
        Vector end = start + dir * 3f;
        foreach (var side in MatchManager.Instance.Players)
        {
            foreach (var other in side)
            {
                if (other == null || other == _player || other == excluded) continue;
                if (DistanceToSegment(other.transform.position, start, end) < Player.playerBodyRadius)
                    return false;
            }
        }
        return true;
    }

    private void MovePlayer(Player player, Vector dir, float dist)
    {
        Vector newPos = player.transform.position + dir * dist;
        newPos.x = Math.Clamp(newPos.x, MoveSkill.leftBoundary, MoveSkill.rightBoundary);
        newPos.y = Math.Clamp(newPos.y, MoveSkill.bottomBoundary, MoveSkill.topBoundary);
        player.transform.position = newPos;
    }

    private static float DistanceToSegment(Vector point, Vector a, Vector b)
    {
        Vector ab = b - a;
        float abLenSq = ab.SqrMagnitude;
        if (abLenSq <= 0.0001f)
            return Vector.Distance(point, a);
        float t = Math.Clamp(Vector.Dot(point - a, ab) / abLenSq, 0f, 1f);
        return Vector.Distance(point, a + ab * t);
    }

    public void Refresh() { }
}
