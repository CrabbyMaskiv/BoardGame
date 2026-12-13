using System;
using System.Collections.Generic;

namespace BoardGame;

/// <summary>
/// 协防（规则书5.3 Draymond / 5.5 Iguodala·防守重心）：不消耗行动力，
/// 防守回合开启协防区域（持续到本回合结束），任何持球者经过附近都会触发横移 vs 控球拼点。
/// </summary>
public class HelpDefenseSkill : ISkill
{
    private readonly Player _player;
    private readonly HelpDefenseCollider _collider;

    public bool isActive { get; private set; }

    public float BaseMobilityCost { get; } = 0f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public HelpDefenseSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
        _collider = new HelpDefenseCollider(player, Player.defendColliderWidth, Player.defendColliderLength);
        // 插在身体碰撞体之前，确保拼点在身体阻挡之前判定
        player.colliders.Insert(0, _collider);
    }

    public bool Feasible()
    {
        if (_player.side == MatchManager.Instance.currentOffenseSide)
        {
            LastFailReason = _player.name + " can only help defend on defense";
            return false;
        }
        LastFailReason = "";
        return true;
    }

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 0) return;

        isActive = true;
        _player.SetDefenseFocus(EDefenseFocus.Help, true);
        _collider.Enable();
        Console.WriteLine($"{_player.name} activates help defense");
    }

    public void Refresh()
    {
        isActive = false;
        _player.SetDefenseFocus(EDefenseFocus.Help, false);
        _collider.Disable();
    }
}
