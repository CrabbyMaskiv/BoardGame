using System;

namespace BoardGame;

public class DiceManager
{
    private static readonly Lazy<DiceManager> _instance = new(() => new DiceManager());

    public static DiceManager Instance => _instance.Value;

    private Random random = Random.Shared;

    private DiceManager() { }

    /// <summary>
    /// 在比赛初始化前设置种子；相同种子会重新开始同一掷骰序列。
    /// 传入 null 恢复默认随机模式。当前单例供单场比赛顺序调用。
    /// </summary>
    public void SetSeed(int? seed)
    {
        random = seed.HasValue ? new Random(seed.Value) : Random.Shared;
    }

    public int Roll(int sides)
    {
        return random.Next(1, sides + 1);
    }
    public int Roll1D20()
    {
        return Roll(20);
    }
    public int Roll2D6()
    {
        return Roll(6) + Roll(6);
    }
}
