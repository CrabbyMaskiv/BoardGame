using System;
using System.Collections.Generic;
using System.Linq;

namespace BoardGame;

public class MatchupSkill : ISkill
{
    private readonly Player _player;
    private Action<float> _onAccelerateListener;
    private Action<float> _onChangeDirectionListener;
    private Action _onStopListener;

    public float BaseMobilityCost { get; } = 1f; // 规则书2.3：切换对位人消耗1点行动力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters => new[]
    {
        new SkillParameter { Name = "target", Pattern = BuildTargetPattern(), Note = "opponent index" }
    };

    internal MatchupSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public bool Feasible()
    {
        if (_player.side == MatchManager.Instance.currentOffenseSide)
        {
            LastFailReason = _player.name + " can only change matchup on defense";
            return false;
        }
        if (_player.mobility < MobilityCost.GetModifiedValue())
        {
            LastFailReason = _player.name + " insufficient mobility";
            return false;
        }
        if (!MatchManager.Instance.GetOpponents(_player).Any(IsAlternativeTarget))
        {
            LastFailReason = _player.name + " has no other opponent to guard";
            return false;
        }
        LastFailReason = "";
        return true;
    }

    public void Use(params object[] args)
    {
        if (args.Length < 1 || args[0] is not Player target) return;
        TryChangeTarget(target);
    }

    internal bool TryChangeTarget(Player target)
    {
        if (!IsAlternativeTarget(target))
        {
            LastFailReason = _player.name + " requires a different matchup target";
            return false;
        }
        if (!Feasible()) return false;
        if (!MatchManager.Instance.GetOpponents(_player).Contains(target))
        {
            LastFailReason = "Matchup target must belong to the opposing team";
            return false;
        }

        AssignForSetup(target);
        _player.SpendMobility(MobilityCost.GetModifiedValue());
        return true;
    }

    private bool IsAlternativeTarget(Player? target) => target != null && target != _player.matchup;

    private string BuildTargetPattern()
    {
        var opponents = MatchManager.Instance.Players[1 - _player.side];
        var indices = Enumerable.Range(0, opponents.Length).Where(i => IsAlternativeTarget(opponents[i])).ToArray();
        return indices.Length == 0 ? "(none)" : $"({string.Join("|", indices)})";
    }

    /// <summary>Initial/new-possession assignment is free, even when old mobility is exhausted.</summary>
    internal void AssignForSetup(Player target)
    {
        if (!MatchManager.Instance.GetOpponents(_player).Contains(target))
            throw new ArgumentException("Matchup target must belong to the opposing team", nameof(target));
        DetachFromMatchup();
        _player.matchup = target;
        AttachToMatchup();
    }

    private void AttachToMatchup()
    {
        if (_player.matchup == null) return;

        _onAccelerateListener = angle =>
        {
            
        };

        _onChangeDirectionListener = angle =>
        {
            
        };

        _onStopListener = () =>
        {
            
        };

        _player.matchup.OnAccelerate.Attach(_onAccelerateListener);
        _player.matchup.OnChangeDirection.Attach(_onChangeDirectionListener);
        _player.matchup.OnStop.Attach(_onStopListener);
    }

    private void DetachFromMatchup()
    {
        if (_player.matchup == null) return;

        _player.matchup.OnAccelerate.Detach(_onAccelerateListener);
        _player.matchup.OnChangeDirection.Detach(_onChangeDirectionListener);
        _player.matchup.OnStop.Detach(_onStopListener);
    }

    public void Refresh() { }
}
