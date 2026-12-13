using System;
using System.Linq;
using System.Collections.Generic;

namespace BoardGame.TrainingBridge;

/// <summary>Deterministic basketball-like defaults; coordinates are in feet.</summary>
public sealed class FixedSetupPolicy : IMatchSetupPolicy
{
    public int SelectJumper(MatchManager match, int side) =>
        Enumerable.Range(0, match.Players[side].Length)
            .OrderByDescending(i => match.Players[side][i].vertical.Value)
            .ThenBy(i => i).First();

    public Player SetupHalfCourt(MatchManager match)
    {
        int side = match.currentOffenseSide;
        float direction = side == 0 ? 1 : -1;
        float angle = side == 0 ? 0 : MathF.PI;
        var offense = match.Players[side];
        // Role selection uses base ratings: conditional modifiers may need positions not set yet.
        var handler = offense.OrderByDescending(p => p.handling.Value)
            .ThenByDescending(p => p.speed.Value).First();
        handler.transform = new Transform(0, 0, angle); // Rules require the handler at midcourt.
        var offBall = offense.Where(p => p != handler)
            .OrderByDescending(p => p.shooting.Value).ToArray();
        // Two wings, weak-side corner and a low-post player. Fewer players use a prefix.
        var spots = new (float x, float y)[] { (20, 18), (20, -18), (32, 22), (34, -6) };
        for (int i = 0; i < offBall.Length; i++)
            offBall[i].transform = new Transform(direction * spots[i].x, spots[i].y, angle);

        // Match physical profiles without assuming roster indexes are basketball positions.
        var attackers = offense.OrderByDescending(p => p.physicality.Value)
            .ThenByDescending(p => p.vertical.Value).ToArray();
        var defenders = match.Players[1-side].OrderByDescending(p => p.physicality.Value)
            .ThenByDescending(p => p.vertical.Value).ToArray();
        var basket = match.GetBasketPosition(side);
        for (int i = 0; i < defenders.Length; i++)
        {
            var target = attackers[i % attackers.Length];
            var defender = defenders[i];
            float dx = basket.x - target.transform.x, dy = basket.y - target.transform.y;
            float length = MathF.Sqrt(dx*dx + dy*dy);
            // Extra defenders in uneven rosters form a staggered help position.
            float gap = 4f + 3.5f * (i / attackers.Length);
            defender.transform = new Transform(target.transform.x + gap * dx / length,
                target.transform.y + gap * dy / length, (MathF.Atan2(-dy, -dx) + 2 * MathF.PI) % (2 * MathF.PI));
            defender.Matchup.AssignForSetup(target);
            defender.SetDefenseFocus(EDefenseFocus.Mark, true);
            defender.SetDefenseFocus(EDefenseFocus.BoxOut, false);
        }
        return handler;
    }

    public void SetupTransitionDefense(MatchManager match)
    {
        // Preserve all locations and the actual rebounder/stealer's possession.
        // Assign the closest still-unmatched attacker; deterministic ties use roster order.
        var opponents = match.Players[match.currentOffenseSide];
        var unmatched = new HashSet<Player>(opponents);
        foreach (var defender in match.Players[1-match.currentOffenseSide])
        {
            var candidates = unmatched.Count == 0 ? opponents : opponents.Where(unmatched.Contains);
            var target = candidates.OrderBy(p => DistanceSquared(defender, p)).First();
            unmatched.Remove(target);
            defender.Matchup.AssignForSetup(target);
            defender.SetDefenseFocus(EDefenseFocus.Mark, true);
        }
    }

    private static float DistanceSquared(Player a, Player b)
    {
        float dx = a.transform.x - b.transform.x, dy = a.transform.y - b.transform.y;
        return dx*dx + dy*dy;
    }
}
