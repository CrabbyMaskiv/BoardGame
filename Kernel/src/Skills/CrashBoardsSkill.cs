using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 积极拼抢（规则书5.10 Tristan Thompson·篮板手）：
/// 仅在队友选择投篮后可用，消耗1点体力，移动最多5英尺并获得一个加速标记。
/// 不消耗行动力。移动为直线直达（与撤步/背转身一致，不做逐格碰撞检测）。
/// </summary>
public class CrashBoardsSkill : ISkill
{
    public const float MaxDistance = 5f;

    private readonly Player _player;
    private bool _usedThisTurn;

    public float BaseMobilityCost { get; } = 0f; // 规则书只写消耗1体力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = new[]
    {
        new SkillParameter { Name = "dist", Pattern = "[0-5]", Optional = true, Note = "move distance, defaults to 5" },
        new SkillParameter { Name = "angle", Pattern = "[0-6.2832]", Optional = true, Note = "direction angle in radians, defaults to facing the basket" }
    };

    public CrashBoardsSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (_usedThisTurn)
        {
            LastFailReason = _player.name + " already crashed the boards this turn";
            return false;
        }
        bool teammateShooting = false;
        foreach (var teammate in MatchManager.Instance.Players[_player.side])
        {
            if (teammate != null && teammate != _player && teammate.isShooting)
            {
                teammateShooting = true;
                break;
            }
        }
        if (!teammateShooting)
        {
            LastFailReason = _player.name + " needs a teammate to be shooting";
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

    /// <summary>args[0]：移动距离（≤5，默认5）；args[1]：方向角度（默认朝篮筐）。</summary>
    public void Use(params object[] args)
    {
        if (!Feasible()) return;

        float dist = MaxDistance;
        if (args.Length >= 1 && (!float.TryParse(Convert.ToString(args[0]), out dist) || dist < 0 || dist > MaxDistance))
        {
            Console.WriteLine($"Crash boards distance must be 0~{MaxDistance} ft");
            return;
        }

        float angle;
        if (args.Length >= 2)
        {
            if (!float.TryParse(Convert.ToString(args[1]), out angle)) return;
        }
        else
        {
            var basket = MatchManager.Instance.GetBasketPosition(_player.side);
            var diff = basket - _player.transform.position;
            angle = MathF.Atan2(diff.y, diff.x);
        }

        _usedThisTurn = true;
        _player.SpendStamina(1);

        Vector newPos = _player.transform.position + Vector.FromAngle(angle) * dist;
        newPos.x = Math.Clamp(newPos.x, MoveSkill.leftBoundary, MoveSkill.rightBoundary);
        newPos.y = Math.Clamp(newPos.y, MoveSkill.bottomBoundary, MoveSkill.topBoundary);
        _player.transform.position = newPos;

        _player.SetSpeedUpMarker(angle);
        Console.WriteLine($"{_player.name} crashes the boards, moves {dist:F1} ft and gains a speed-up marker");
    }

    public void Refresh() => _usedThisTurn = false;
}
