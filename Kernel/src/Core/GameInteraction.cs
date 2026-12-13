namespace BoardGame;

/// <summary>将比赛流程与具体终端实现隔离的输入输出端口。</summary>
public interface IGameInteraction
{
    string Prompt(string message);
    void Write(string message);
    void WriteLine(string message);
}

public sealed class ConsoleGameInteraction : IGameInteraction
{
    public string Prompt(string message) => ConsoleHelper.PromptAndRead(message);
    public void Write(string message) => System.Console.Write(message);
    public void WriteLine(string message) => System.Console.WriteLine(message);
}
