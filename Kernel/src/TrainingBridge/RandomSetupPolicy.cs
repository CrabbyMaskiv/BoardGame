using System;
using System.Collections.Generic;

namespace BoardGame.TrainingBridge;

/// <summary>Seeded, spread half-court setups for training.</summary>
internal sealed class RandomSetupPolicy : IMatchSetupPolicy
{
    private static readonly (float X, float Y)[] OffBallSpots =
        { (16, 12), (16, -12), (30, 16), (30, -16) };
    private readonly Random random;
    private readonly FixedSetupPolicy defaults = new();

    public RandomSetupPolicy(int? seed) => random = seed.HasValue ? new Random(seed.Value ^ 0x53AE1029) : new Random();

    public int SelectJumper(MatchManager match, int side) => defaults.SelectJumper(match, side);

    public Player SetupHalfCourt(MatchManager match)
    {
        int side = match.currentOffenseSide;
        float direction = side == 0 ? 1 : -1;
        float heading = side == 0 ? 0 : MathF.PI;
        var offense = Shuffled(match.Players[side]);
        var spots = Shuffled(OffBallSpots);
        offense[0].transform = new Transform(0, Between(-5, 5), heading);
        var occupied = new List<Vector> { offense[0].transform.position };
        for (int i = 1; i < offense.Length; i++)
        {
            var spot = spots[i - 1];
            offense[i].transform = new Transform(direction * (spot.X + Between(-3, 3)), spot.Y + Between(-3, 3), heading);
            occupied.Add(offense[i].transform.position);
        }

        var basket = match.GetBasketPosition(side);
        AssignMatchups(match, (defender, target) =>
        {
            Vector position = PlaceDefender(target.transform.position, basket, direction, occupied);
            float angle = MathF.Atan2(target.transform.y - position.y, target.transform.x - position.x);
            defender.transform = new Transform(position, (angle + 2 * MathF.PI) % (2 * MathF.PI));
            defender.SetDefenseFocus(EDefenseFocus.BoxOut, false);
            occupied.Add(position);
        });
        return offense[0];
    }

    public void SetupTransitionDefense(MatchManager match) => AssignMatchups(match);

    private void AssignMatchups(MatchManager match, Action<Player, Player>? place = null)
    {
        int side = match.currentOffenseSide;
        var attackers = Shuffled(match.Players[side]);
        var defenders = Shuffled(match.Players[1 - side]);
        for (int i = 0; i < defenders.Length; i++)
        {
            var target = attackers[i % attackers.Length];
            place?.Invoke(defenders[i], target);
            defenders[i].Matchup.AssignForSetup(target);
            defenders[i].SetDefenseFocus(EDefenseFocus.Mark, true);
        }
    }

    private Vector PlaceDefender(Vector target, Vector basket, float direction, List<Vector> occupied)
    {
        float approach = MathF.Atan2(basket.y - target.y, basket.x - target.x);
        for (int attempt = 0; attempt < 40; attempt++)
        {
            float angle = approach + Between(-0.75f, 0.75f);
            float gap = Between(4, 8);
            var position = new Vector(target.x + gap * MathF.Cos(angle), target.y + gap * MathF.Sin(angle));
            if (direction * position.x >= 1 && direction * position.x <= 44 && MathF.Abs(position.y) <= 23
                && IsClear(position, occupied))
                return position;
        }

        // Spaced grid as a bounded fallback if a matchup's neighborhood is crowded.
        for (int x = 4; x <= 44; x += 5)
            for (int y = -20; y <= 20; y += 5)
            {
                var position = new Vector(direction * x, y);
                if (IsClear(position, occupied)) return position;
            }
        throw new InvalidOperationException("No clear half-court position for defender");
    }

    private static bool IsClear(Vector point, List<Vector> occupied) =>
        occupied.TrueForAll(other => Vector.Distance(other, point) > 2 * Player.playerBodyRadius);

    private float Between(float low, float high) => low + (high - low) * random.NextSingle();

    private T[] Shuffled<T>(T[] values)
    {
        var copy = (T[])values.Clone();
        random.Shuffle(copy.AsSpan());
        return copy;
    }
}
