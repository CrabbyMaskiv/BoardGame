using System;

namespace BoardGame;

/// <summary>Field goal if resolved now, before free throws or rebounds.</summary>
public sealed record ShotEstimate(int Difficulty, int ShootingModifier, double UnblockedMakeProbability,
    double BlockProbability, double FieldGoalProbability, int PointValue)
{
    public double ExpectedPoints => PointValue * FieldGoalProbability;

    public static ShotEstimate Calculate(Player shooter)
    {
        var manager = MatchManager.Instance;
        int difficulty = manager.GetShotDifficulty(shooter, log: false);
        int modifier = shooter.AbilityModifier(EAbility.Shooting, ShootSkill.PhaseShotRoll);
        double survives = 1;
        foreach (var defender in manager.GetOpponents(shooter))
        {
            if (defender == null) continue;
            modifier += defender.OnContestShot(shooter)?.GetValue(ShootSkill.PhaseShotRoll) ?? 0;
            if (!defender.CanContestBlock(shooter)) continue;
            float distance = Vector.Distance(defender.transform.position, shooter.transform.position);
            int advantage = defender.AbilityModifier(EAbility.Vertical, ShootSkill.PhaseBlockContest)
                + BlockSkill.GetDistancePenalty(distance)
                - shooter.AbilityModifier(EAbility.Vertical, ShootSkill.PhaseBlockContest);
            survives *= 1 - BlockChance(advantage);
        }
        double unblocked = Math.Clamp((21.0 + modifier - difficulty) / 20, 0, 1);
        return new(difficulty, modifier, unblocked, 1 - survives, survives * unblocked,
            manager.IsBeyondThreePointLine(shooter) ? 3 : 2);
    }

    internal static double BlockChance(int advantage)
    {
        // Both normal and critical defender wins stop the shot. Ties are rerolled.
        int wins = 0, losses = 0;
        for (int d = 2; d <= 12; d++)
        for (int s = 2; s <= 12; s++)
        {
            int ways = (6 - Math.Abs(7 - d)) * (6 - Math.Abs(7 - s));
            if (d + advantage > s) wins += ways;
            if (d + advantage < s) losses += ways;
        }
        return (double)wins / (wins + losses);
    }
}
