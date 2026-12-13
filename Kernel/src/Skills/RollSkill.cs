using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 顺下终结（规则书5.10 Tristan Thompson·挡拆终结者）：
/// 仅在正在设置掩护时可用，消耗1点体力，
/// 向朝向篮筐方向移动最多5英尺并获得一个加速标记。不消耗行动力。
/// </summary>
public class RollSkill : ISkill
{
    public const float MaxDistance = 5f;

    private readonly Player _player;

    public float BaseMobilityCost { get; } = 0f; // 规则书只写消耗1体力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = new[]
    {
        new SkillParameter { Name = "dist", Pattern = "[0-5]", Optional = true, Note = "move distance, defaults to 5; direction is toward the basket" }
    };

    public RollSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (!_player.Screen.isActive)
        {
            LastFailReason = _player.name + " must be setting a screen";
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

    /// <summary>args[0]：移动距离（≤5，默认5）。方向固定朝篮筐。</summary>
    public void Use(params object[] args)
    {
        if (!Feasible()) return;

        float dist = MaxDistance;
        if (args.Length >= 1 && (!float.TryParse(Convert.ToString(args[0]), out dist) || dist < 0 || dist > MaxDistance))
        {
            Console.WriteLine($"Roll distance must be 0~{MaxDistance} ft");
            return;
        }

        var basket = MatchManager.Instance.GetBasketPosition(_player.side);
        var diff = basket - _player.transform.position;
        float angle = MathF.Atan2(diff.y, diff.x);

        _player.SpendStamina(1);

        Vector newPos = _player.transform.position + Vector.FromAngle(angle) * dist;
        newPos.x = Math.Clamp(newPos.x, MoveSkill.leftBoundary, MoveSkill.rightBoundary);
        newPos.y = Math.Clamp(newPos.y, MoveSkill.bottomBoundary, MoveSkill.topBoundary);
        _player.transform.position = newPos;

        _player.SetSpeedUpMarker(angle);
        Console.WriteLine($"{_player.name} rolls to the basket, moves {dist:F1} ft and gains a speed-up marker");
    }

    public void Refresh() { }
}
