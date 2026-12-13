using System;

namespace BoardGame;

/// <summary>
/// 写意传球（规则书5.1 Curry）：一种特殊的传球，基础消耗同普通传球（1点行动力）。
/// 在判断是否被抢断的拼点中获得+2修正；
/// 额外进行一个难度为传球距离（英尺）的控球检定，失败时球传出界，攻防转换。
/// </summary>
public class CreativePassSkill : PassSkill
{
    public CreativePassSkill(Player player) : base(player)
    {
    }

    public override PassResult Resolve()
    {
        if (target == null)
            return new PassResult { stolen = false, stealer = null, target = target };

        Console.WriteLine($"\n{_player.name} attempts a creative pass to {target.name}...");

        var handlingBonus = new AttributeModifier<int>("Creative pass bonus", 2);
        var outcome = TryIntercept(handlingBonus, out var stealer);
        if (outcome == InterceptOutcome.Stolen)
        {
            Console.WriteLine($"{stealer.name} steals the ball!");
            return new PassResult { stolen = true, stealer = stealer, target = target };
        }
        if (outcome == InterceptOutcome.TippedOutOfBounds)
            return new PassResult { outOfBounds = true, target = null };

        // 额外控球检定：难度 = 传球距离英尺数的一半（向上取整，规则书4.3.3）
        float distance = Vector.Distance(_player.transform.position, target.transform.position);
        int difficulty = (int)MathF.Ceiling(distance * 0.5f);
        Console.WriteLine($"{_player.name} creative pass control check (difficulty {difficulty})...");
        if (!_player.Check(EAbility.Handling, difficulty))
        {
            Console.WriteLine($"{_player.name} passes the ball out of bounds!");
            return new PassResult { stolen = false, stealer = null, target = null, outOfBounds = true };
        }

        Console.WriteLine($"{_player.name} pass complete, ball reaches {target.name}");
        return new PassResult { stolen = false, stealer = null, target = target };
    }
}
