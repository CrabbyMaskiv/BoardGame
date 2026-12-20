using System;
using System.Linq;

namespace BoardGame.TrainingBridge;

public sealed record Formation(int Handler, float[][] Offense, float[][] Defense, int[] Matchups);

// Coordinates on the wire are in feet, with the offense always attacking toward +X.
internal sealed class LearnedSetupPolicy(Func<object, Formation> choose) : IMatchSetupPolicy
{
    private readonly FixedSetupPolicy defaults = new();
    public int SelectJumper(MatchManager match, int side) => defaults.SelectJumper(match, side);
    public void SetupTransitionDefense(MatchManager match) => defaults.SetupTransitionDefense(match);

    public Player SetupHalfCourt(MatchManager match)
    {
        int side = match.currentOffenseSide;
        var attackers = match.Players[side];
        var defenders = match.Players[1-side];
        // Read base attributes only. A player may have no transform yet, or a stale one.
        var plan = choose(new {
            side, score = new[] { match.Score[side], match.Score[1-side] },
            players = attackers.Concat(defenders).Select(p => new {
                ratings = new[] { p.shooting.Value, p.vertical.Value, p.lateral.Value,
                                   p.physicality.Value, p.handling.Value, p.speed.Value },
                stamina = p.stamina, max_stamina = p.staminaMax.Value, imbalance = p.offBalanceCount,
                skills = p.CustomSkills.Keys,
                buffs = p.Buffs.Select(b => new { name = b.GetType().FullName,
                    stacks = b.StackCount, turns = p.GetBuffTurnsLeft(b) })
            })
        });
        Validate(plan);
        float sign = side == 0 ? 1 : -1;
        for (int i = 0; i < 5; i++)
        {
            var pos = plan.Offense[i];
            attackers[i].transform = new Transform(sign * pos[0], sign * pos[1], side == 0 ? 0 : MathF.PI);
        }
        for (int i = 0; i < 5; i++)
        {
            var pos = plan.Defense[i];
            var target = attackers[plan.Matchups[i]];
            float x = sign * pos[0], y = sign * pos[1];
            float angle = MathF.Atan2(target.transform.y - y, target.transform.x - x);
            var player = defenders[i];
            player.transform = new Transform(x, y, (angle + 2 * MathF.PI) % (2 * MathF.PI));
            player.Matchup.AssignForSetup(target);
            player.SetDefenseFocus(EDefenseFocus.BoxOut, false);
            player.SetDefenseFocus(EDefenseFocus.Mark, true);
        }
        return attackers[plan.Handler];
    }

    internal static void Validate(Formation plan)
    {
        if (plan.Handler is < 0 or >= 5 || plan.Offense?.Length != 5 || plan.Defense?.Length != 5 ||
            plan.Matchups?.Length != 5 || plan.Matchups.Any(i => i is < 0 or >= 5))
            throw new ArgumentException("Expected a 5v5 formation with valid player indices");
        var points = plan.Offense.Concat(plan.Defense).ToArray();
        for (int i = 0; i < points.Length; i++)
        {
            var p = points[i];
            if (p?.Length != 2 || !float.IsFinite(p[0]) || !float.IsFinite(p[1]) ||
                (i == plan.Handler ? p[0] != 0 : p[0] <= 0 || p[0] > 46) || Math.Abs(p[1]) > 25)
                throw new ArgumentException("Invalid half-court position");
            for (int j = 0; j < i; j++)
            {
                float dx = p[0] - points[j][0], dy = p[1] - points[j][1];
                if (dx*dx + dy*dy <= 4 * Player.playerBodyRadius * Player.playerBodyRadius)
                    throw new ArgumentException("Overlapping setup positions");
            }
        }
    }
}
