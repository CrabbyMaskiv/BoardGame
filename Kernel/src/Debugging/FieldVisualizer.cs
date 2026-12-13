using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Text.Json;
using System.Windows.Forms;

namespace BoardGame;

public sealed class ReplayEpisode
{
    public List<JsonElement> Records { get; } = new();
    public static List<ReplayEpisode> Load(string path)
    {
        var episodes = new List<ReplayEpisode>();
        ReplayEpisode? current = null;
        int lineNumber = 0;
        foreach (string line in File.ReadLines(path))
        {
            lineNumber++;
            if (string.IsNullOrWhiteSpace(line)) continue;
            try
            {
                using var doc = JsonDocument.Parse(line);
                var record = doc.RootElement.Clone();
                string? type = record.GetProperty("type").GetString();
                if (type == "reset") { current = new ReplayEpisode(); episodes.Add(current); }
                else if (type != "step" || current == null) throw new FormatException("Expected reset followed by steps");
                var state = record.GetProperty(type == "reset" ? "observation" : "next_observation").GetProperty("state");
                if (state.GetProperty("schema_version").GetInt32() != 2) throw new FormatException("Unsupported snapshot version");
                state.GetProperty("teams").GetArrayLength();
                state.GetProperty("score").GetArrayLength();
                current!.Records.Add(record);
            }
            catch (Exception ex) { throw new FormatException($"Line {lineNumber}: {ex.Message}", ex); }
        }
        if (episodes.Count == 0) throw new FormatException("No episodes in file");
        return episodes;
    }
}

public sealed class FieldVisualizerForm : Form
{
    private List<ReplayEpisode> episodes = new();
    private readonly ComboBox episodeBox = new() { Width = 180, DropDownStyle = ComboBoxStyle.DropDownList };
    private readonly TrackBar slider = new() { Dock = DockStyle.Bottom, Minimum = 0, TickStyle = TickStyle.None };
    private readonly TextBox details = new() { Dock = DockStyle.Right, Width = 350, Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Both };
    private readonly Label status = new() { Dock = DockStyle.Top, Height = 32 };
    private readonly CourtCanvas canvas = new() { Dock = DockStyle.Fill };
    private readonly Timer timer = new() { Interval = 500 };
    private readonly Button play = new() { Text = "播放 / 暂停", AutoSize = true };
    public FieldVisualizerForm(string? path = null)
    {
        Text = "篮球对局历史回放";
        Size = new Size(1350, 760); MinimumSize = new Size(1000, 600);
        var toolbar = new FlowLayoutPanel { Dock = DockStyle.Top, Height = 40 };
        var open = new Button { Text = "打开记录" };
        var previous = new Button { Text = "← 上一步" };
        var next = new Button { Text = "下一步 →" };
        toolbar.Controls.AddRange(new Control[] { open, episodeBox, previous, next, play });
        Controls.Add(canvas); Controls.Add(details); Controls.Add(status); Controls.Add(slider); Controls.Add(toolbar);
        open.Click += (_, _) => { using var dialog = new OpenFileDialog { Filter = "对局记录 (*.jsonl)|*.jsonl|所有文件|*.*" }; if (dialog.ShowDialog() == DialogResult.OK) LoadFile(dialog.FileName); };
        previous.Click += (_, _) => MoveStep(-1); next.Click += (_, _) => MoveStep(1);
        play.Click += (_, _) => timer.Enabled = !timer.Enabled && episodes.Count > 0;
        timer.Tick += (_, _) => { if (slider.Value == slider.Maximum) timer.Stop(); else MoveStep(1); };
        slider.ValueChanged += (_, _) => ShowStep();
        episodeBox.SelectedIndexChanged += (_, _) => { if (episodeBox.SelectedIndex < 0) return; timer.Stop(); slider.Value = 0; slider.Maximum = episodes[episodeBox.SelectedIndex].Records.Count - 1; ShowStep(); };
        if (path != null) Shown += (_, _) => LoadFile(path);
    }
    private void LoadFile(string path)
    {
        timer.Stop();
        try
        {
            var loaded = ReplayEpisode.Load(path);
            episodeBox.Items.Clear(); episodes = loaded;
            for (int i = 0; i < episodes.Count; i++) episodeBox.Items.Add($"对局 {i + 1} ({episodes[i].Records.Count - 1} 步)");
            episodeBox.SelectedIndex = 0; Text = "历史回放 — " + Path.GetFileName(path);
        }
        catch (Exception ex) { MessageBox.Show(this, ex.Message, "无法读取记录"); }
    }
    private void MoveStep(int delta) => slider.Value = Math.Clamp(slider.Value + delta, 0, slider.Maximum);
    protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
    {
        switch (keyData)
        {
            case Keys.Left: timer.Stop(); MoveStep(-1); return true;
            case Keys.Right: timer.Stop(); MoveStep(1); return true;
            case Keys.Home: slider.Value = 0; return true;
            case Keys.End: slider.Value = slider.Maximum; return true;
            case Keys.Space: play.PerformClick(); return true;
        }
        return base.ProcessCmdKey(ref msg, keyData);
    }
    private void ShowStep()
    {
        if (episodeBox.SelectedIndex < 0) return;
        var record = episodes[episodeBox.SelectedIndex].Records[slider.Value];
        bool initial = slider.Value == 0;
        var state = record.GetProperty(initial ? "observation" : "next_observation").GetProperty("state");
        canvas.State = state; canvas.Invalidate();
        status.Text = $"步骤 {slider.Value}/{slider.Maximum}（操作后状态）  比分 {state.GetProperty("score")}  行动方 {state.GetProperty("current_turn_side")}  进攻方 {state.GetProperty("current_offense_side")}  倒计时 {state.GetProperty("shot_clock")}";
        details.Text = initial ? "初始状态\r\n" : "本步动作\r\n" + Pretty(record.GetProperty("action")) + "\r\n奖励 " + record.GetProperty("rewards") + "\r\n";
        var info = record.GetProperty("info");
        details.AppendText("\r\n本步终端输出\r\n" +
            (info.TryGetProperty("terminal_output", out var output) ? output.GetString() : "此旧记录未保存终端输出。") + "\r\n");
        details.AppendText("\r\n记录信息\r\n" + Pretty(info));
        if (record.TryGetProperty("decision", out var decision)) details.AppendText("\r\n决策评分\r\n" + Pretty(decision));
        details.AppendText("\r\n完整球员状态\r\n" + Pretty(state.GetProperty("teams")));
        details.SelectionStart = 0;
        details.SelectionLength = 0;
        details.ScrollToCaret();
    }
    private static string Pretty(JsonElement value) => JsonSerializer.Serialize(value, new JsonSerializerOptions { WriteIndented = true });
    protected override void Dispose(bool disposing) { if (disposing) timer.Dispose(); base.Dispose(disposing); }
}

internal sealed class CourtCanvas : Control
{
    public JsonElement State { get; set; }
    private int canvasWidth = 920, canvasHeight = 500;
    private float scale = 10;
    public CourtCanvas() { DoubleBuffered = true; BackColor = Color.FromArgb(34, 139, 34); }
    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        canvasWidth = Math.Max(92, ClientSize.Width - 40);
        scale = Math.Min(canvasWidth / 92f, Math.Max(50, ClientSize.Height - 40) / 50f);
        canvasWidth = (int)(92 * scale); canvasHeight = (int)(50 * scale);
        var g = e.Graphics; g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
        DrawCourt(g);
        if (State.ValueKind != JsonValueKind.Object) return;
        foreach (var team in State.GetProperty("teams").EnumerateArray())
        foreach (var player in team.GetProperty("players").EnumerateArray())
        {
            if (player.ValueKind == JsonValueKind.Null) continue;
            var position = player.GetProperty("position");
            var point = WorldToScreen(new Vector(position.GetProperty("x").GetSingle(), position.GetProperty("y").GetSingle()));
            int side = player.GetProperty("side").GetInt32();
            using var brush = new SolidBrush(side == 0 ? Color.RoyalBlue : Color.Firebrick);
            g.FillEllipse(brush, point.X - 12, point.Y - 12, 24, 24);
            if (player.GetProperty("has_ball").GetBoolean()) { using var ball = new Pen(Color.Orange, 4); g.DrawEllipse(ball, point.X - 15, point.Y - 15, 30, 30); }
            float angle = player.GetProperty("direction_rad").GetSingle();
            using var direction = new Pen(Color.Yellow, 2);
            g.DrawLine(direction, point.X, point.Y, point.X + 22 * MathF.Cos(angle), point.Y - 22 * MathF.Sin(angle));
            g.DrawString($"{(side == 0 ? "A" : "B")}{player.GetProperty("index")}", Font, Brushes.White, point.X - 9, point.Y - 8);
            g.DrawString(player.GetProperty("name").GetString(), Font, Brushes.White, point.X - 20, point.Y + 17);
        }
    }
    private void DrawCourt(Graphics g)
    {
        Pen whitePen = new Pen(Color.White, 2);
        Pen centerLinePen = new Pen(Color.White, 3);
        
        // 边界
        int margin = 20;
        Rectangle courtBounds = new Rectangle(margin, margin, canvasWidth, canvasHeight);
        g.DrawRectangle(whitePen, courtBounds);
        
        // 中线
        int centerX = margin + canvasWidth / 2;
        g.DrawLine(centerLinePen, centerX, margin, centerX, margin + canvasHeight);
        
        // 三分线（简化为半圆弧）
        int threePointRadius = (int)(24 * scale); // NBA三分线约6.75米
        
        // 左侧篮筐和三分线
        int leftBasketX = margin + (int)(5.25f * scale); // 篮筐离底线约5.25英尺
        int basketY = margin + canvasHeight / 2;
        
        g.DrawArc(whitePen, 
            leftBasketX - threePointRadius, 
            basketY - threePointRadius, 
            threePointRadius * 2, 
            threePointRadius * 2, 
            -90, 180); // 半圆，从-90度到90度
        
        // 右侧篮筐和三分线
        int rightBasketX = margin + canvasWidth - (int)(5.25f * scale);
        
        g.DrawArc(whitePen, 
            rightBasketX - threePointRadius, 
            basketY - threePointRadius, 
            threePointRadius * 2, 
            threePointRadius * 2, 
            90, 180); // 半圆，从90度到270度
        
        // 篮筐
        int basketRadius = 5;
        g.FillEllipse(Brushes.Orange, leftBasketX - basketRadius, basketY - basketRadius, basketRadius * 2, basketRadius * 2);
        g.FillEllipse(Brushes.Orange, rightBasketX - basketRadius, basketY - basketRadius, basketRadius * 2, basketRadius * 2);
        
        whitePen.Dispose();
        centerLinePen.Dispose();
    }

    private PointF WorldToScreen(Vector position)
    {
        int margin = 20;
        return new PointF(
            margin + (position.x + 46) * scale,
            margin + (25 - position.y) * scale
        );
    }

}
