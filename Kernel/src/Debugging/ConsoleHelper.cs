using System;

namespace BoardGame;

public static class ConsoleHelper
{
    /// <summary>
    /// 单独打印 [Prompt] 行后读取一行输入。
    /// 注意：[Prompt] 必须单独占一行，以便 Unity 侧的 BeginOutputReadLine (按换行拆分)
    /// 能够明确识别到完整的 "[Prompt]" 标记，不会和提示信息在同一行被部分拆分。
    /// </summary>
    public static string PromptAndRead()
    {
        Console.WriteLine("[Prompt]");
        return Console.ReadLine() ?? "";
    }

    /// <summary>
    /// 先单独一行打印提示信息，再单独一行打印 [Prompt]，然后读取一行输入。
    /// 将 message 与 [Prompt] 拆分为两行，避免 Console.Out 的缓冲拆分导致 Unity
    /// 端 IsPrompt(EndsWith("[Prompt]")) 判断失效。
    /// </summary>
    public static string PromptAndRead(string message)
    {
        // message 可能包含换行符，按行写出保证边界清晰
        if (!string.IsNullOrEmpty(message))
        {
            foreach (var line in message.Replace("\r\n", "\n").Split('\n'))
            {
                Console.WriteLine(line);
            }
        }
        Console.WriteLine("[Prompt]");
        return Console.ReadLine() ?? "";
    }
}