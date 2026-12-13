using System;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 口袋传球（规则书5.1 Curry）：消耗1点行动力1点体力进行传球，
/// 在判断是否被抢断的拼点中控球能力+1。
/// 如果传球目标在三分线内、而自己在三分线外，
/// 则目标接到传球后下一回合投篮能力+1（以限时buff形式挂载到接球人身上，集中管理）。
/// </summary>
public class PocketPassSkill : PassSkill
{
    public PocketPassSkill(Player player) : base(player)
    {
    }

    public override bool Feasible()
    {
        if (!base.Feasible()) return false;
        if (_player.stamina < 1)
        {
            LastFailReason = _player.name + " insufficient stamina";
            return false;
        }
        LastFailReason = "";
        return true;
    }

    public override void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 1) return;
        if (!TryResolveTeammate(args[0], out var passTarget)) return;
        _player.SpendMobility(MobilityCost.GetModifiedValue());
        _player.SpendStamina(1);
        target = passTarget;
        _player.BeginPass(this);
    }

    public override PassResult Resolve()
    {
        if (target == null)
            return new PassResult { stolen = false, stealer = null, target = target };

        Console.WriteLine($"\n{_player.name} throws a pocket pass to {target.name}...");

        // 被抢断拼点中控球+1
        var handlingBonus = new AttributeModifier<int>("Pocket pass bonus", 1);
        var outcome = TryIntercept(handlingBonus, out var stealer);
        if (outcome == InterceptOutcome.Stolen)
        {
            Console.WriteLine($"{stealer.name} steals the ball!");
            return new PassResult { stolen = true, stealer = stealer, target = target };
        }
        if (outcome == InterceptOutcome.TippedOutOfBounds)
            return new PassResult { outOfBounds = true, target = null };

        // 几何条件：目标在三分线内且自己在三分线外 → 接球人下一回合投篮+1
        // 限时2个回合RefreshAll：本回合结束倒数到1，下一回合结束移除，
        // 即恰好覆盖"接到传球后的下一回合"。
        var matchManager = MatchManager.Instance;
        if (!matchManager.IsBeyondThreePointLine(target) && matchManager.IsBeyondThreePointLine(_player))
        {
            target.AddBuff(new PocketPassCatchBuff(), 2);
        }

        Console.WriteLine($"{_player.name} pass complete, ball reaches {target.name}");
        return new PassResult { stolen = false, stealer = null, target = target };
    }
}
