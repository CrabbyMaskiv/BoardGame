using System;
using System.Collections.Generic;

namespace BoardGame;

public class MoveSkill : ISkill
{
    public static float topBoundary = 25;
    public static float bottomBoundary = -25;
    public static float leftBoundary = -46;
    public static float rightBoundary = 46;

    // 规则限定：move 曲率参数 r 的取值范围 [-0.1, 0.1]（1/英尺，|r| 越大转弯越急）
    public const float MinCurvature = -0.1f;
    public const float MaxCurvature = 0.1f;

    private readonly Player _player;

    public float BaseMobilityCost { get; } = 0f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    // 有加速标记时移动方向由标记决定，move 没有 angle 参数（Use 也不读 args[2]）；
    // 无标记时 angle 必填，且 r 必须占位（可填 0）才能传 angle，故两者均非可选。
    public IReadOnlyList<SkillParameter> Parameters
    {
        get
        {
            bool hasMarker = _player.speedUpMarker != null;
            var parameters = new List<SkillParameter>
            {
                new SkillParameter { Name = "dist", Pattern = BuildDistPattern(), Note = "move distance (ft); upper bound estimated from current mobility and speed-up marker, contest interference not accounted" },
                new SkillParameter { Name = "r", Pattern = "[-0.1-0.1]", Optional = hasMarker, Note = "curvature (1/radius), range -0.1~0.1, 0 = straight line, negative bends the other way" }
            };
            if (!hasMarker)
                parameters.Add(new SkillParameter { Name = "angle", Pattern = "[0-6.2832]", Note = "direction angle in radians" });
            return parameters;
        }
    }

    internal MoveSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }
    private bool IsWithinBoundary(Transform transform)
    {
        return transform.x >= leftBoundary && transform.x <= rightBoundary &&
               transform.y >= bottomBoundary && transform.y <= topBoundary;
    }
    public bool Feasible()
    {

        if (_player.hasMovedThisTurn)
        {
            LastFailReason = _player.name + " has already moved this turn";
            return false;
        }
        if (_player.isShooting || _player.isBlocking || _player.isPassing)
        {
            LastFailReason = _player.name + " cannot move after shooting, blocking or passing";
            return false;
        }
        if (_player.mobility <= 0)
        {
            LastFailReason = _player.name + " insufficient mobility";
            return false;
        }

        LastFailReason = "";
        return true;
    }

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length == 0) return;

        float dist;
        float r;
        try
        {
            dist = Convert.ToSingle(args[0]);
            r = args.Length > 1 ? Convert.ToSingle(args[1]) : 0;
        }
        catch
        {
            return;
        }

        if (r < MinCurvature || r > MaxCurvature)
        {
            Console.WriteLine($"{_player.name} move: curvature r must be within [{MinCurvature}, {MaxCurvature}], got {r}");
            return;
        }

        bool hasDirectionalMarker = _player.speedUpMarker != null;
        if (!hasDirectionalMarker && args.Length < 3)
        {
            return;
        }
        float moveDir;
        float costFactor;

        if (hasDirectionalMarker)
        {
            moveDir = _player.speedUpMarker.angle;
            costFactor = 0.25f; // 规则书：有加速标记时每1点行动力移动4英尺
        }
        else
        {
            moveDir = Convert.ToSingle(args[2]);
            costFactor = 0.5f;  // 规则书：每1点行动力移动2英尺
        }

        foreach(var collider in _player.colliders)
        {
            if(collider.IsEnabled())
            {
                costFactor += collider.MovementCostPenalty;
            }
        }

        _player.OnStartDribble.Invoke();
        _player.MarkMoved();

        float step = 0.1f;
        float moved = 0;
        float spentCost = 0;
        Transform current = _player.transform;
        current.angle = moveDir;
        _player.AddMovementTrailPoint(current.position, costFactor);
        HashSet<Player> blockedChecked = new();

        while (moved < dist)
        {
            float stepDist = Math.Min(step, dist - moved);
            Transform next = current.Move(stepDist, r);
            if (!IsWithinBoundary(next))
            {
                _player.transform = current;
                _player.SpendMobility(spentCost);
                return;
            }

            foreach (var opponent in MatchManager.Instance.GetOpponents(_player))
            {
                if (opponent == null) continue;

                foreach (var collider in opponent.colliders)
                {
                    if (!collider.IsEnabled()) continue;
                    if (!collider.Collide(next)) continue;

                    // Circle colliders represent player bodies and always physically block movement.
                    if (collider is CircleCollider)
                    {
                        Console.WriteLine($"{_player.name} is blocked by {opponent.name}");
                        _player.ClearSpeedUpMarker();
                        _player.transform = current;
                        _player.SpendMobility(spentCost);
                        return;
                    }

                    if (blockedChecked.Contains(opponent)) continue;
                    collider.SpendStamina(_player);
                    var contestResult = collider.Contest(_player);
                    if (contestResult == ContestResult.Failure)
                    {
                        // 失败：不影响移动（规则书4.3.2/4.3.4/4.3.6）
                        blockedChecked.Add(opponent);
                        continue;
                    }

                    Console.WriteLine($"{_player.name} is contested by {opponent.name}");
                    _player.ClearSpeedUpMarker();
                    _player.transform = current;
                    _player.SpendMobility(spentCost);

                    // 强硬掩护者：掩护成功阻挡对手时给予对方1~3失衡（规则书5.3/5.10，等概率随机）
                    if (collider is ScreenCollider && collider.Owner?.GetBuff<BoardGame.Buffs.HardScreenBuff>() != null)
                    {
                        int screenOffBalance = DiceManager.Instance.Roll(3);
                        _player.AddOffBalance(screenOffBalance);
                        Console.WriteLine($"{collider.Owner.name} lands a hard screen, {_player.name} gets {screenOffBalance} off-balance");
                    }

                    // 对抗性防守：盯防持球者获得普通成功时，持球者获得1失衡（规则书5.5）
                    if (collider is DefendCollider
                        && contestResult == ContestResult.Success
                        && _player.hasBall
                        && collider.Owner?.GetBuff<BoardGame.Buffs.PhysicalDefenseBuff>() != null)
                        _player.AddOffBalance(1);

                    if (contestResult == ContestResult.CriticalSuccess && _player.hasBall)
                    {
                        // 大成功：抢断（规则书4.3.2，仅对持球者）
                        MatchManager.Instance.StealBallDuringMove(opponent, _player);
                    }
                    return;
                }
            }

            float stepCost = stepDist * costFactor;
            if ((int)Math.Ceiling(spentCost + stepCost) > _player.mobility)
            {
                _player.transform = current;
                _player.SetSpeedUpMarkerAngle(current.angle);
                _player.SpendMobility(spentCost);
                return;
            }

            current = next;
            spentCost += stepCost;
            _player.AddMovementTrailPoint(current.position, costFactor);
            moved += stepDist;

            if (hasDirectionalMarker)
                _player.SetSpeedUpMarkerAngle(current.angle);
        }

        _player.transform = current;
        _player.SetSpeedUpMarkerAngle(current.angle);
        _player.SpendMobility(spentCost);
    }

    public void Refresh()
    {
        _player.StartTurnMobility(Player.playerMaxMobility);
    }

    private string BuildDistPattern()
    {
        float costFactor = _player.speedUpMarker != null ? 0.25f : 0.5f;
        float maxDist = _player.mobility / costFactor;
        return FormattableString.Invariant($"(0-{maxDist:F1}]");
    }
}