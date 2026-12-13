using System;

namespace BoardGame;

/// <summary>Interactive terminal shell; command semantics live in CommandDispatcher.</summary>
public sealed class ConsoleCommandLoop
{
    private readonly MatchManager manager;
    private readonly CommandDispatcher dispatcher;
    private readonly RosterLoader rosterLoader;

    public ConsoleCommandLoop(MatchManager manager)
    {
        this.manager = manager;
        dispatcher = new CommandDispatcher();
        rosterLoader = new RosterLoader(manager);
    }

    public void Run()
    {
        Console.WriteLine("=== Basketball Board Game Debug Tool ===");
        rosterLoader.LoadInteractive();
        manager.StartMatch();
        while (true)
        {
            SnapshotWriter.WriteAll(manager);
            Console.WriteLine("\n" + new string('=', 60));
            manager.PrintCurrentScore();
            Console.WriteLine($"Current Turn: Team {(manager.currentTurnSide == 0 ? 'A' : 'B')}");
            Console.WriteLine($"Offense: Team {(manager.currentOffenseSide == 0 ? 'A' : 'B')}");
            Console.WriteLine($"Shot clock: {manager.ShotClock}s");
            Console.WriteLine(new string('=', 60));
            string input = ConsoleHelper.PromptAndRead("\n> ").Trim();
            if (string.IsNullOrEmpty(input)) continue;
            if (input.Equals("exit", StringComparison.OrdinalIgnoreCase)) return;
            try { dispatcher.ExecuteCommand(input); }
            catch (Exception ex) { Console.WriteLine($"Error: {ex.Message}"); }
        }
    }
}
