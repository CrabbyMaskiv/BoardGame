using System;
using System.Linq;
using BoardGame.TrainingBridge;

namespace BoardGame.Tests;

internal static class SetupTests
{
    public static int Run()
    {
        var match = MatchManager.Instance;
        var setup = new FixedSetupPolicy();
        void Check(bool condition, string message)
        {
            if (!condition) throw new Exception("Setup: " + message);
        }
        for (int countA = 1; countA <= 5; countA++)
        for (int countB = 1; countB <= 5; countB++)
        for (int side = 0; side < 2; side++)
        {
            match.SetPlayerCounts(countA, countB);
            foreach (int team in new[] { 0, 1 })
            for (int index = 0; index < match.Players[team].Length; index++)
            {
                var p = new Player("Same name", index, index, 2, index, index, 2, 50);
                p.SetSide(team);
                p.StartTurnMobility(0); // Setup must not depend on previous remaining mobility.
                match.Players[team][index] = p;
            }
            match.currentOffenseSide = side;
            match.currentTurnSide = side;
            var offense = match.Players[side];
            var defense = match.Players[1-side];
            Check(setup.SelectJumper(match, side) == offense.Length-1, "highest vertical jumper");
            var handler = setup.SetupHalfCourt(match);
            Check(handler == offense[^1], "highest handling ball handler");
            Check(handler.transform.x == 0 && handler.transform.y == 0, "midcourt handler");
            Check(defense.All(p => p.matchup != null && offense.Contains(p.matchup)), "all matchups assigned with zero mobility");
            Check(defense.All(p => p.mobility == 0 && p.mobilitySpentThisTurn == 0), "free setup");
            Check(defense.Select(p => p.matchup).Distinct().Count() == Math.Min(offense.Length, defense.Length), "no duplicate assignments before coverage");
            foreach (var p in offense.Concat(defense))
            {
                Check(MathF.Abs(p.transform.x) <= 46 && MathF.Abs(p.transform.y) <= 25, "in court");
                if (p != handler) Check(side == 0 ? p.transform.x > 0 : p.transform.x < 0, "correct half court");
            }
            var all = offense.Concat(defense).ToArray();
            for (int i = 0; i < all.Length; i++)
            for (int j = i+1; j < all.Length; j++)
            {
                float dx = all[i].transform.x-all[j].transform.x;
                float dy = all[i].transform.y-all[j].transform.y;
                Check(dx*dx+dy*dy >= 9, "no overlapping bodies");
            }
            var positions = all.Select(p => (p.transform.x, p.transform.y)).ToArray();
            setup.SetupTransitionDefense(match);
            Check(all.Select(p => (p.transform.x, p.transform.y)).SequenceEqual(positions), "transition keeps positions");
            Check(defense.All(p => offense.Contains(p.matchup)), "transition matchups");
        }
        Console.WriteLine("[PASS] Fixed setup: both halves, all 1-5 player roster pairs, abilities, free matchups, spacing and transition positions");
        return 0;
    }
}
