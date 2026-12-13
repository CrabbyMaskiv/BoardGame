using System;

namespace BoardGame;

class Program
{
    [STAThread]
    static int Main(string[] args)
    {
        if (args.Length >= 1 && args[0] == "replay")
        {
            System.Windows.Forms.Application.EnableVisualStyles();
            System.Windows.Forms.Application.Run(new FieldVisualizerForm(args.Length > 1 ? args[1] : null));
            return 0;
        }
        if (args.Length == 1 && args[0] == "train")
            return TrainingBridge.TrainingHost.Run();
        if (args.Length > 0)
        {
            if (args.Length != 2 || args[0] != "--seed" || !int.TryParse(args[1], out int seed))
            {
                Console.Error.WriteLine("Usage: BoardGame [--seed <int>] | train. Tests: dotnet run --project tests/BoardGame.Tests.csproj");
                return 1;
            }
            DiceManager.Instance.SetSeed(seed);
        }
        try
        {
            new ConsoleCommandLoop(MatchManager.Instance).Run();
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Program error: {ex.Message}");
            Console.WriteLine(ex.StackTrace);
            return 1;
        }
        return 0;
    }
}
