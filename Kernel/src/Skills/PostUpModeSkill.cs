using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 进入背身模式（规则书5.6 LeBron）：消耗2点行动力。
/// 背身模式下控球+2、无法获得加速标记；传球或投篮后自动取消。
/// </summary>
public class PostUpModeSkill : ISkill
{
    private readonly Player _player;

    public float BaseMobilityCost { get; } = 2f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public PostUpModeSkill(Player player)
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
        if (_player.GetBuff<PostUpModeBuff>() != null)
        {
            LastFailReason = _player.name + " is already in post-up mode";
            return false;
        }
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
        _player.AddBuff(new PostUpModeBuff());
        Console.WriteLine($"{_player.name} enters post-up mode (handling +2, no speed-up marker)");
    }

    public void Refresh() { }
}
