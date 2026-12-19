using System;
using System.Collections.Generic;
using BoardGame;

namespace BoardGame;

public struct PassResult
{
    public bool stolen;
    public Player stealer;
    public Player target;
    /// <summary>传球出界（规则书5.1写意传球：控球检定失败时球传出界，攻防转换）。</summary>
    public bool outOfBounds;
}

public class PassSkill : ISkill
{
    protected readonly Player _player;
    public Player target { get; protected set; }

    public float BaseMobilityCost { get; } = 1f; // 规则书4.3.3：传球消耗1点行动力、不消耗体力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; protected set; } = "";

    public IReadOnlyList<SkillParameter> Parameters => new[]
    {
        new SkillParameter { Name = "j", Pattern = BuildTargetPattern(), Note = "teammate index" }
    };

    public PassSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    public virtual bool Feasible()
    {
        if (!_player.hasBall)
        {
            LastFailReason = _player.name + " does not have the ball";
            return false;
        }
        if (_player.isPassing)
        {
            LastFailReason = _player.name + " already has a queued pass";
            return false;
        }
        if(_player.isShooting)
        {
            LastFailReason = _player.name + " cannot pass while shooting";
            return false;
        }
        if (_player.mobility < MobilityCost.GetModifiedValue()){
            LastFailReason = _player.name + " insufficient mobility";
            return false;
        }
        if (ValidTeammateIndices().Count == 0)
        {
            LastFailReason = _player.name + " has no teammate to pass to";
            return false;
        }
        LastFailReason = "";
        return true;
    }
    public virtual void Use(params object[] args)
    {
        if (!Feasible()) return;
        if(args.Length != 1) return;
        if (!TryResolveTeammate(args[0], out var passTarget)) return;
        _player.SpendMobility(MobilityCost.GetModifiedValue());
        target = passTarget;
        _player.BeginPass(this);
    }

    public virtual PassResult Resolve()
    {
        try
        {
            if (target == null)
                return new PassResult { stolen = false, stealer = null, target = target };

            Console.WriteLine($"\n{_player.name} passes to {target.name}...");

            var outcome = TryIntercept(null, out var stealer);
            if (outcome == InterceptOutcome.Stolen)
            {
                Console.WriteLine($"{stealer.name} steals the ball!");
                return new PassResult { stolen = true, stealer = stealer, target = target };
            }
            if (outcome == InterceptOutcome.TippedOutOfBounds)
                return new PassResult { outOfBounds = true, target = null };

            Console.WriteLine($"{_player.name} pass complete, ball reaches {target.name}");
            return new PassResult { stolen = false, stealer = null, target = target };
        }
        finally
        {
            // 通知"传球已结算"（背身模式等监听）
            _player.OnPassResolved.Invoke();
        }
    }

    /// <summary>本次传球对特定防守者的额外修正（如高吊传球对远离目标的防守者-3横移）。</summary>
    protected virtual AttributeModifier<int>? GetDefenderPenalty(Player defender) => null;

    /// <summary>传球拦截的三种结局。</summary>
    protected enum InterceptOutcome
    {
        /// <summary>无人拦截，传球成功。</summary>
        Complete,
        /// <summary>球被抢断。</summary>
        Stolen,
        /// <summary>球被拨出界（冒险抢断普通成功，规则书5.3）。</summary>
        TippedOutOfBounds
    }

    /// <summary>
    /// 让所有身体碰撞体处于传球路径上的防守者与传球者进行横移 vs 控球拼点（规则书4.3.3）。
    /// handlingBonus：拼点期间临时挂在传球者控球上的修正（如写意传球+2、口袋传球+1）。
    /// </summary>
    protected InterceptOutcome TryIntercept(AttributeModifier<int> handlingBonus, out Player stealer)
    {
        stealer = null;
        var matchManager = MatchManager.Instance;
        var passStart = _player.transform.position;
        var passEnd = target.transform.position;

        if (handlingBonus != null)
            _player.handling.AddModifier(handlingBonus);
        try
        {
            foreach (var defender in matchManager.GetOpponents(_player))
            {
                if (defender == null)
                    continue;

                // 规则书4.3.3：只有球员身体碰撞体处于传球路径上的防守者才参与拼点
                float bodyRadius = defender.bodyCollider is CircleCollider body ? body.radius : 0f;
                float distanceToPassLine = DistanceToSegment(defender.transform.position, passStart, passEnd);
                if (distanceToPassLine >= bodyRadius)
                    continue;

                var defenderPenalty = GetDefenderPenalty(defender);
                if (defenderPenalty != null)
                    defender.lateral.AddModifier(defenderPenalty);
                ContestResult stealResult;
                bool gambling = defender.GetBuff<BoardGame.Buffs.GambleStealBuff>()?.Enabled == true;
                try
                {
                    stealResult = defender.OnStealPass(_player, target, distanceToPassLine, gambling);
                }
                finally
                {
                    if (defenderPenalty != null)
                        defender.lateral.RemoveModifier(defenderPenalty);
                }

                // 冒险抢断（规则书5.3）：大成功=抢断；普通成功=球被拨出界；失败=自己获得3失衡
                if (gambling)
                {
                    if (stealResult == ContestResult.CriticalSuccess)
                    {
                        stealer = defender;
                        return InterceptOutcome.Stolen;
                    }
                    if (stealResult == ContestResult.Success)
                        return InterceptOutcome.TippedOutOfBounds;
                    defender.AddOffBalance(3);
                    Console.WriteLine($"{defender.name} gambles and misses, gets 3 off-balance");
                    continue;
                }

                // 规则书4.3.3：大成功=抢断；普通成功=碰到球但传球仍完成，接球人+1失衡（多名防守者普通成功可叠加）
                if (stealResult == ContestResult.CriticalSuccess)
                {
                    stealer = defender;
                    return InterceptOutcome.Stolen;
                }
                if (stealResult == ContestResult.Success)
                {
                    target.AddOffBalance(1);
                    Console.WriteLine($"{defender.name} gets a hand on the pass, {target.name} +1 off-balance");
                }
            }
            return InterceptOutcome.Complete;
        }
        finally
        {
            if (handlingBonus != null)
                _player.handling.RemoveModifier(handlingBonus);
        }
    }

    protected static float DistanceToSegment(Vector point, Vector a, Vector b)
    {
        Vector ab = b - a;
        float abLenSq = ab.SqrMagnitude;
        if (abLenSq <= 0.0001f)
            return Vector.Distance(point, a);

        float t = Vector.Dot(point - a, ab) / abLenSq;
        t = Math.Clamp(t, 0f, 1f);
        Vector projection = a + ab * t;
        return Vector.Distance(point, projection);
    }

    public virtual void Refresh()
    {
        _player.SetPassing(false);
        target = null;
    }

    /// <summary>args[0] 支持传入 Player 实例或本方队友序号（int 或可解析的数字字符串）。</summary>
    protected bool TryResolveTeammate(object arg, out Player teammate)
    {
        if (arg is Player p)
        {
            teammate = p;
            return true;
        }

        int index;
        if (arg is int i)
        {
            index = i;
        }
        else if (!int.TryParse(Convert.ToString(arg), out index))
        {
            teammate = null;
            return false;
        }

        var teammates = MatchManager.Instance.Players[_player.side];
        if (index < 0 || index >= teammates.Length || teammates[index] == null)
        {
            Console.WriteLine($"Pass: invalid teammate index {index}");
            teammate = null;
            return false;
        }
        teammate = teammates[index];
        return true;
    }

    private string BuildTargetPattern()
    {
        var indices = ValidTeammateIndices();
        return indices.Count == 0 ? "(none)" : "(" + string.Join("|", indices) + ")";
    }

    /// <summary>本方除自己外的非空队友序号，即 pass 类技能的有效目标集合（为空则技能不可行）。</summary>
    private List<int> ValidTeammateIndices()
    {
        var teammates = MatchManager.Instance.Players[_player.side];
        var indices = new List<int>();
        for (int k = 0; k < teammates.Length; k++)
            if (teammates[k] != null && teammates[k] != _player)
                indices.Add(k);
        return indices;
    }
}
