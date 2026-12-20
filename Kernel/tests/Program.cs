using System;
using System.IO;

namespace BoardGame.Tests;

internal static class Program
{
    [STAThread]
    private static int Main()
    {
        // Find the checkout root independently of the shell's working directory.
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory != null && !File.Exists(Path.Combine(directory.FullName, "BoardGame.csproj")))
            directory = directory.Parent;
        if (directory == null)
        {
            Console.Error.WriteLine("Run the test executable from its build directory inside the Kernel checkout.");
            return 1;
        }
        string originalDirectory = Directory.GetCurrentDirectory();
        try
        {
            Directory.SetCurrentDirectory(directory.FullName);
            return Verify.Run() + BallActionTests.Run() + SetupTests.Run() + ReplayTests.Run();
        }
        finally { Directory.SetCurrentDirectory(originalDirectory); }
    }
}
