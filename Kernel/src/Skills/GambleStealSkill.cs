using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 冒险抢断（规则书5.3 Draymond·防守重心）：不消耗行动力，防守回合开启。
/// 本回合内传球路线经过附近时与传球者横移 vs 控球拼点。
/// </summary>
public class GambleStealSkill : ISkill
{
    private readonly Player _player;
    private GambleStealBuff? _buff;

    public float BaseMobilityCost { get; } = 0f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    public GambleStealSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (_player.side == MatchManager.Instance.currentOffenseSide)
        {
            LastFailReason = _player.name + " can only gamble steal on defense";
            return false;
        }
        LastFailReason = "";
        return true;
    }

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 0) return;

        _buff ??= new GambleStealBuff();
        if (_player.GetBuff<GambleStealBuff>() == null)
            _player.AddBuff(_buff);
        _buff.Enabled = true;
        _player.SetDefenseFocus(EDefenseFocus.Gamble, true);
        Console.WriteLine($"{_player.name} activates gamble steal");
    }

    public void Refresh()
    {
        if (_buff != null)
            _buff.Enabled = false;
        _player.SetDefenseFocus(EDefenseFocus.Gamble, false);
    }
}
