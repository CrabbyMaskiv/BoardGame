using System;
using System.Globalization;
using System.IO;
using System.Linq;
using BoardGame;

namespace BoardGame;

/// <summary>Parses shared text commands and invokes the existing game skills.</summary>
public sealed class CommandDispatcher
{
    private readonly MatchManager manager;

    /// <summary>Shared command execution for the console and training bridge; exceptions reach the caller.</summary>
    public void ExecuteCommand(string input)
    {
        var parts = input.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0) throw new ArgumentException("Empty command");
        string command = parts[0].ToLowerInvariant();
        switch (command)
        {
            case "move":
                HandleMove(parts);
                break;
            case "pass":
                HandlePass(parts);
                break;
            case "shoot":
                HandleShoot(parts);
                break;
            case "block":
                HandleBlock(parts);
                break;
            case "screen":
                HandleScreen(parts);
                break;
            case "steal":
                HandleSteal(parts);
                break;
            case "matchup":
                HandleMatchup(parts);
                break;
            case "focus":
                HandleFocus(parts);
                break;
            case "accelerate":
                HandleAccelerate(parts);
                break;
            case "changedirection":
                HandleChangeDirection(parts);
                break;
            case "stop":
                HandleStop(parts);
                break;
            case "custom":
                HandleCustom(parts);
                break;
            case "proceed":
                manager.Proceed();
                Console.WriteLine("Turn advanced");
                break;
            default:
                throw new ArgumentException("Unknown command");
        }
    }

    private void HandleMove(string[] parts)
    {
        if (parts.Length < 3)
        {
            Console.WriteLine("Usage: move <i> <dist> [r] [angle]");
            return;
        }

        int i = int.Parse(parts[1]);
        float dist = float.Parse(parts[2]);
        float r = parts.Length >= 4 ? float.Parse(parts[3]) : 0f;

        var player = manager.Players[manager.currentTurnSide][i];

        if (!player.Move.Feasible()) { Console.WriteLine($"{player.name}: {player.Move.LastFailReason}"); return; }
        if (parts.Length >= 4 && (r < MoveSkill.MinCurvature || r > MoveSkill.MaxCurvature))
        {
            Console.WriteLine($"{player.name} move: curvature r must be within [{MoveSkill.MinCurvature}, {MoveSkill.MaxCurvature}], got {r}");
            return;
        }

        if (parts.Length == 3)
        {
            // Distance only, requires speedUpMarker
            player.Move.Use(dist);
        }
        else if (parts.Length == 4)
        {
            // Distance + curvature
            player.Move.Use(dist, r);
        }
        else
        {
            // Distance + curvature + angle
            float angle = float.Parse(parts[4]);
            player.Move.Use(dist, r, angle);
        }
        
        Console.WriteLine($"{player.name} moved to ({player.transform.x:F1}, {player.transform.y:F1}, {player.transform.angle:F2})");
        Console.WriteLine($"Remaining mobility: {player.mobility:F1}");
    }

    private void HandlePass(string[] parts)
    {
        if (parts.Length < 2)
        {
            Console.WriteLine("Usage: pass <j>");
            return;
        }

        int j = int.Parse(parts[1]);

        var passer = manager.Players[manager.currentTurnSide].FirstOrDefault(player => player != null && player.hasBall);
        if (passer == null)
        {
            Console.WriteLine("No ball carrier on current team");
            return;
        }

        var target = manager.Players[manager.currentTurnSide][j];
        if (!passer.Pass.Feasible()) { Console.WriteLine($"{passer.name}: {passer.Pass.LastFailReason}"); return; }
        passer.Pass.Use(target);
        Console.WriteLine($"{passer.name} passes to {target.name}");
    }

    private void HandleShoot(string[] parts)
    {
        if (parts.Length < 2)
        {
            Console.WriteLine("Usage: shoot <i>");
            return;
        }

        int i = int.Parse(parts[1]);
        var player = manager.Players[manager.currentTurnSide][i];
        if (!player.Shoot.Feasible()) { Console.WriteLine($"{player.name}: {player.Shoot.LastFailReason}"); return; }
        player.Shoot.Use();
        Console.WriteLine($"{player.name} shoots");
    }

    // Handle block command
    private void HandleBlock(string[] parts)
    {
        if (parts.Length < 2)
        {
            Console.WriteLine("Usage: block <i>");
            return;
        }

        int i = int.Parse(parts[1]);
        var player = manager.Players[manager.currentTurnSide][i];
        if (!player.Block.Feasible()) { Console.WriteLine($"{player.name}: {player.Block.LastFailReason}"); return; }
        player.Block.Use();
        Console.WriteLine($"{player.name} blocks");
    }

    private void HandleScreen(string[] parts)
    {
        if (parts.Length is < 2 or > 3)
        {
            Console.WriteLine("Usage: screen <i> [angle]");
            return;
        }

        int i = int.Parse(parts[1]);
        var player = manager.Players[manager.currentTurnSide][i];
        if (!player.Screen.Feasible()) { Console.WriteLine($"{player.name}: {player.Screen.LastFailReason}"); return; }
        if (parts.Length == 2)
        {
            player.Screen.Use();
            return;
        }
        if (player.Screen.isActive) { Console.WriteLine("Use screen <i> without an angle to exit screen mode"); return; }
        if (!float.TryParse(parts[2], NumberStyles.Float, CultureInfo.InvariantCulture, out float angle)
            || !ScreenSkill.IsValidAngle(angle))
        {
            Console.WriteLine("Screen angle must be in [0, 6.2832] radians");
            return;
        }
        player.Screen.Use(angle);
    }

    private void HandleSteal(string[] parts)
    {
        if (parts.Length != 2) { Console.WriteLine("Usage: steal <i>"); return; }
        var player = manager.Players[manager.currentTurnSide][int.Parse(parts[1])];
        if (!player.Steal.Feasible()) { Console.WriteLine($"{player.name}: {player.Steal.LastFailReason}"); return; }
        player.Steal.Use();
    }

    private void HandleMatchup(string[] parts)
    {
        if (parts.Length != 3) { Console.WriteLine("Usage: matchup <defender-i> <opponent-j>"); return; }
        var defender = manager.Players[manager.currentTurnSide][int.Parse(parts[1])];
        var opponent = manager.Players[1 - manager.currentTurnSide][int.Parse(parts[2])];
        if (!defender.Matchup.TryChangeTarget(opponent)) { Console.WriteLine(defender.Matchup.LastFailReason); return; }
        Console.WriteLine($"{defender.name} is now guarding {opponent.name}");
    }

    private void HandleFocus(string[] parts)
    {
        if (parts.Length is < 3 or > 4) { Console.WriteLine("Usage: focus <i> <mark|boxout> [on|off]"); return; }
        if (manager.currentTurnSide == manager.currentOffenseSide)
        {
            Console.WriteLine("Defense focus can only be selected on defense");
            return;
        }
        var player = manager.Players[manager.currentTurnSide][int.Parse(parts[1])];
        if (!Enum.TryParse<EDefenseFocus>(parts[2], true, out var focus)
            || focus is not (EDefenseFocus.Mark or EDefenseFocus.BoxOut))
        {
            Console.WriteLine("Focus must be mark or boxout; help and gamble are activated by their player skills");
            return;
        }
        bool enabled = parts.Length == 4
            ? parts[3].Equals("on", StringComparison.OrdinalIgnoreCase)
            : !player.HasDefenseFocus(focus);
        if (parts.Length == 4 && !parts[3].Equals("on", StringComparison.OrdinalIgnoreCase) && !parts[3].Equals("off", StringComparison.OrdinalIgnoreCase))
        {
            Console.WriteLine("Focus state must be on or off");
            return;
        }
        player.SetDefenseFocus(focus, enabled);
        Console.WriteLine($"{player.name} turns {(enabled ? "on" : "off")} {focus} focus");
    }

    private void HandleAccelerate(string[] parts)
    {
        if (parts.Length < 3)
        {
            Console.WriteLine("Usage: accelerate <i> <angle>");
            return;
        }

        int i = int.Parse(parts[1]);
        float angle = float.Parse(parts[2]);
        
        var player = manager.Players[manager.currentTurnSide][i];

        if (!player.Accelerate.Feasible()) { Console.WriteLine($"{player.name}: {player.Accelerate.LastFailReason}"); return; }
        player.Accelerate.Use(angle);
        Console.WriteLine($"{player.name} accelerates, direction {angle:F2}");
    }

    private void HandleChangeDirection(string[] parts)
    {
        if (parts.Length < 3)
        {
            Console.WriteLine("Usage: changedirection <i> <angle>");
            return;
        }

        int i = int.Parse(parts[1]);
        float angle = float.Parse(parts[2]);
        
        var player = manager.Players[manager.currentTurnSide][i];

        if (!player.ChangeDirection.Feasible()) { Console.WriteLine($"{player.name}: {player.ChangeDirection.LastFailReason}"); return; }
        player.ChangeDirection.Use(angle);
        Console.WriteLine($"{player.name} changes direction to {angle:F2}");
    }

    private void HandleStop(string[] parts)
    {
        if (parts.Length < 2)
        {
            Console.WriteLine("Usage: stop <i>");
            return;
        }

        int i = int.Parse(parts[1]);
        var player = manager.Players[manager.currentTurnSide][i];

        if (!player.Stop.Feasible()) { Console.WriteLine($"{player.name}: {player.Stop.LastFailReason}"); return; }
        player.Stop.Use();
        Console.WriteLine($"{player.name} stops");
    }

    private void HandleCustom(string[] parts)
    {
        // custom <i> <skillName> [args...]
        if (parts.Length < 3)
        {
            Console.WriteLine("Usage: custom <i> <skillName> [args...]");
            Console.WriteLine("  i - 0-based index of player on current turn side");
            Console.WriteLine("  skillName - exact CustomSkills key, or unique short name (text after the last '.')");
            Console.WriteLine("  args - variable arguments passed to skill.Use() (strings parsed by skill)");
            return;
        }

        int i = int.Parse(parts[1]);
        string skillName = parts[2];

        var player = manager.Players[manager.currentTurnSide][i];
        if (player == null)
        {
            Console.WriteLine($"Player {i} not found on turn side Team {(manager.currentTurnSide == 0 ? 'A' : 'B')}");
            return;
        }

        string matchedKey;
        ISkill skill;
        if (player.CustomSkills.TryGetValue(skillName, out var exact))
        {
            matchedKey = skillName;
            skill = exact;
        }
        else
        {
            var matches = player.CustomSkills
                .Where(kv => kv.Key == skillName
                             || kv.Key.EndsWith("." + skillName)
                             || ShortNameOf(kv.Key) == skillName)
                .ToList();

            if (matches.Count != 1)
            {
                Console.WriteLine(matches.Count == 0
                    ? $"No custom skill matching '{skillName}' for {player.name}. Available:"
                    : $"Ambiguous custom skill name '{skillName}' for {player.name}. Available:");
                foreach (var kv in player.CustomSkills)
                    Console.WriteLine($"  {ShortNameOf(kv.Key)} (feasible={kv.Value.Feasible()})");
                Console.WriteLine("Usage: custom <i> <skillName> [args...]");
                return;
            }

            matchedKey = matches[0].Key;
            skill = matches[0].Value;
        }

        if (!skill.Feasible())
        {
            Console.WriteLine($"{player.name}: {skill.LastFailReason}");
            return;
        }

        var args = parts.Skip(3).Cast<object>().ToArray();
        Console.WriteLine($"{player.name} invokes custom skill '{matchedKey}' (args: {(args.Length == 0 ? "none" : string.Join(" ", args))})");
        skill.Use(args);
    }

    private static string ShortNameOf(string key)
    {
        int idx = key.LastIndexOf('.');
        return idx >= 0 ? key.Substring(idx + 1) : key;
    }

    public CommandDispatcher()
    {
        manager = MatchManager.Instance;
    }
}
