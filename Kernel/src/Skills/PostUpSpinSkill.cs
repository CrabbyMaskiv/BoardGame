using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 背转身（规则书5.6 LeBron）：【需要背身模式】消耗1点行动力1点体力，
/// 获得一个加速标记并向前方移动5英尺。释放后取消背身模式。
/// </summary>
public class PostUpSpinSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 1f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = new[]
    {
        new SkillParameter { Name = "angle", Pattern = "[0-6.2832]", Optional = true, Note = "move direction in radians, defaults to facing the basket" }
    };

    public PostUpSpinSkill(Player player)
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

    /// <summary>args[0]：前方移动方向的角度（默认朝篮筐方向）。</summary>
    public void Use(params object[] args)
    {
        if (!Feasible()) return;

        float angle;
        if (args.Length == 0)
        {
            var basket = MatchManager.Instance.GetBasketPosition(_player.side);
            var diff = basket - _player.transform.position;
            angle = MathF.Atan2(diff.y, diff.x);
        }
        else if (!float.TryParse(Convert.ToString(args[0]), out angle))
        {
            return;
        }

        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(1);

        // 先取消背身模式，否则SetSpeedUpMarker的背身守卫会拒绝加速标记
        var mode = _player.GetBuff<PostUpModeBuff>();
        if (mode != null) _player.RemoveBuff(mode);

        _player.SetSpeedUpMarker(angle);
        Vector newPos = _player.transform.position + Vector.FromAngle(angle) * 5f;
        newPos.x = Math.Clamp(newPos.x, MoveSkill.leftBoundary, MoveSkill.rightBoundary);
        newPos.y = Math.Clamp(newPos.y, MoveSkill.bottomBoundary, MoveSkill.topBoundary);
        _player.transform.position = newPos;
        Console.WriteLine($"{_player.name} spins past, gains speed-up marker and moves 5 ft");
    }

    public void Refresh() { }
}
