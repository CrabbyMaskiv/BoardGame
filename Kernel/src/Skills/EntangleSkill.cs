using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 缠绕（规则书5.2 Klay / 5.5 Iguodala）：只能在防守回合使用。
/// 消耗2点体力，使自己对位人的加速/变向/急停行动力消耗-1，直到下次攻防转换。
/// </summary>
public class EntangleSkill : ISkill
{
    private readonly Player _player;
    private EntangleBuff? _buff;

    public float BaseMobilityCost { get; } = 0f; // 防守重心类选择，不消耗行动力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public EntangleSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (_player.side == MatchManager.Instance.currentOffenseSide)
        {
            LastFailReason = _player.name + " can only entangle on defense";
            return false;
        }
        if (_player.matchup == null)
        {
            LastFailReason = _player.name + " has no matchup";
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

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 0) return;

        _player.SpendStamina(2);

        _buff ??= new EntangleBuff();
        _buff.Activate(_player.matchup);
        Console.WriteLine($"{_player.name} entangles {_player.matchup.name}: their accelerate/change/stop cost -1 until possession changes");
    }

    public void Refresh() { }
}
