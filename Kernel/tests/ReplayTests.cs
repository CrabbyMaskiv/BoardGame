using System;
using System.IO;
using System.Reflection;
using System.Drawing;
using System.Windows.Forms;

namespace BoardGame.Tests;

internal static class ReplayTests
{
    public static int Run()
    {
        string path = Path.GetFullPath("../Training/artifacts/runs/replay-demo.jsonl");
        if (!File.Exists(path)) { Console.WriteLine("Replay demo absent; skipping visual smoke check"); return 0; }
        using var form = new FieldVisualizerForm();
        var load = typeof(FieldVisualizerForm).GetMethod("LoadFile", BindingFlags.Instance | BindingFlags.NonPublic)!;
        load.Invoke(form, new object[] { path });
        var slider = (TrackBar)typeof(FieldVisualizerForm).GetField("slider", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(form)!;
        if (slider.Maximum < 1) throw new Exception("No replay steps");
        slider.Value = 1;
        var details = (TextBox)typeof(FieldVisualizerForm).GetField("details", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(form)!;
        if (details.SelectionStart != 0) throw new Exception("Replay details must start at the top");
        slider.Value = slider.Maximum;
        if (details.SelectionStart != 0) throw new Exception("Last step details must start at the top");
        slider.Value = 0;
        load.Invoke(form, new object[] { path }); // Reopening must survive SelectedIndex=-1.
        form.Show(); Application.DoEvents();
        using var bitmap = new Bitmap(form.Width, form.Height);
        form.DrawToBitmap(bitmap, new Rectangle(0, 0, form.Width, form.Height));
        Directory.CreateDirectory("artifacts/tests");
        bitmap.Save("artifacts/tests/replay-preview.png");
        Console.WriteLine("[PASS] Replay load, first/next/last/back, reopen and render");
        return 0;
    }
}

