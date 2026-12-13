using System;
using System.Collections.Generic;
using System.Linq;

namespace BoardGame;

/// <summary>
/// 触发器：向所有监听器发送 TMessage 信息，并收集返回的 TResult 结果
/// </summary>
public class TriggerFunc<TMessage, TResult>
{
    private readonly List<Func<TMessage, TResult>> _listeners = new();

    // 挂载监听器（接收信息，返回结果）
    public void Attach(Func<TMessage, TResult> listener)
    {
        if (listener == null) throw new ArgumentNullException(nameof(listener));
        _listeners.Add(listener);
    }

    // 卸载监听器
    public void Detach(Func<TMessage, TResult> listener)
    {
        _listeners.Remove(listener);
    }

    // 触发：向所有监听器发送信息，返回所有结果的列表
    public IReadOnlyList<TResult> Invoke(TMessage message)
    {
        return _listeners.Select(listener => listener(message)).ToList();
    }

    // 触发：发送信息，并自定义聚合返回值（例如：求和、逻辑与、拼接字符串等）
    public TResult Invoke(TMessage message, Func<IEnumerable<TResult>, TResult> aggregator)
    {
        return aggregator(_listeners.Select(listener => listener(message)));
    }
}

public class Trigger<TMessage>
{
    private readonly List<Action<TMessage>> _listeners = new();

    public void Attach(Action<TMessage> listener) => _listeners.Add(listener);
    public void Detach(Action<TMessage> listener) => _listeners.Remove(listener);

    public void Invoke(TMessage message)
    {
        // 快照遍历：监听器可能在触发过程中Detach自己（如限时buff到期自移除）
        foreach (var listener in _listeners.ToList()) listener(message);
    }
}

public class TriggerFunc<TResult>
{
    private readonly List<Func<TResult>> _listeners = new();

    public void Attach(Func<TResult> listener) => _listeners.Add(listener);
    public void Detach(Func<TResult> listener) => _listeners.Remove(listener);

    public IReadOnlyList<TResult> Invoke() => _listeners.ToList().Select(l => l()).ToList();

    public TResult Invoke(Func<IEnumerable<TResult>, TResult> aggregator) => aggregator(_listeners.ToList().Select(l => l()));
}

public class Trigger
{
    private readonly List<Action> _listeners = new();

    public void Attach(Action listener) => _listeners.Add(listener);
    public void Detach(Action listener) => _listeners.Remove(listener);

    public void Invoke()
    {
        // 快照遍历：监听器可能在触发过程中Detach自己（如限时buff到期自移除）
        foreach (var listener in _listeners.ToList()) listener();
    }
}