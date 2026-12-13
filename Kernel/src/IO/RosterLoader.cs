using System;
using System.IO;
using System.Linq;

namespace BoardGame;

/// <summary>Loads a two-team roster for either console or training initialization.</summary>
public sealed class RosterLoader
{
    private readonly MatchManager manager;
    public RosterLoader(MatchManager manager) => this.manager = manager;

    public void LoadInteractive()
    {
        int offenseCount = ReadPlayerCount("Offense player count");
        int defenseCount = ReadPlayerCount("Defense player count");
        manager.SetPlayerCounts(offenseCount, defenseCount);
        Console.WriteLine($"\nEnter config file path (Offense: {offenseCount}, Defense: {defenseCount}):");
        for (int side = 0; side < 2; side++)
        {
            Console.WriteLine($"\nSide {side} (Team {(side == 0 ? 'A' : 'B')}):");
            for (int index = 0; index < manager.Players[side].Length; index++)
            {
                string path = ConsoleHelper.PromptAndRead($"  Player {index}: ").Trim();
                if (string.IsNullOrEmpty(path))
                {
                    Console.WriteLine("    Creating player with default config");
                    manager.Players[side][index] = CreateDefault(side, index);
                }
                else if (File.Exists(path))
                {
                    manager.Players[side][index] = Load(path, side, index);
                    Console.WriteLine($"    Loaded: {manager.Players[side][index].name}");
                }
                else
                {
                    Console.WriteLine("    File not found, using default config");
                    manager.Players[side][index] = CreateDefault(side, index);
                }
            }
        }
    }

    public void Load(string?[][] rosters)
    {
        if (rosters.Length != 2 || rosters.Any(team => team == null || team.Length < 1 || team.Length > 5))
            throw new ArgumentException("Each of the two teams must contain 1 to 5 players");
        manager.SetPlayerCounts(rosters[0].Length, rosters[1].Length);
        for (int side = 0; side < 2; side++)
            for (int index = 0; index < rosters[side].Length; index++)
                manager.Players[side][index] = string.IsNullOrWhiteSpace(rosters[side][index])
                    ? CreateDefault(side, index) : Load(rosters[side][index]!, side, index);
    }

    private static Player Load(string path, int side, int index)
    {
        var player = PlayerConfig.LoadFromFile(path);
        player.SetSide(side);
        return player;
    }

    private static Player CreateDefault(int side, int index)
    {
        var player = new Player($"Player_{side}_{index}", 0, 0, 0, 0, 0, 0, 50);
        player.SetSide(side);
        return player;
    }

    private static int ReadPlayerCount(string label)
    {
        while (true)
        {
            string input = ConsoleHelper.PromptAndRead($"{label}: ").Trim();
            if (int.TryParse(input, out int count) && count > 0) return count;
            Console.WriteLine("Please enter an integer greater than 0");
        }
    }
}
