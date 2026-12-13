
using System;

namespace BoardGame;

public interface ICollider
{
    /// <summary>碰撞体所有者。</summary>
    Player Owner { get; }
    public void Enable();
    public void Disable();
    public bool IsEnabled();
    public bool Collide(Transform other);
    public bool IsAffecting(Player other);
    /// <summary>与经过的球员进行拼点并返回原始结果（供移动结算区分大成功/普通成功/失败）。</summary>
    public ContestResult Contest(Player other);
    public void SpendStamina(Player other);
    public float MovementCostPenalty { get; }
}

public class BoxCollider : ICollider
{
    private bool isEnabled = false;
    public Player owner;
    Player ICollider.Owner => owner;
    public float width;
    public float length;
    public virtual float MovementCostPenalty => 0f;
    public int SelfStaminaCost = 1;
    public int OtherStaminaCost = 1;

    public BoxCollider(Player owner, float width, float length)
    {
        this.owner = owner;
        this.width = width;
        this.length = length;
    }

    public void Enable()
    {
        isEnabled = true;
    }

    public void Disable()
    {
        isEnabled = false;
    }

    public bool IsEnabled()
    {
        return isEnabled;
    }

    public bool Collide(Transform other)
    {
        if (!IsEnabled()) return false;

        // 将 other 的中心转换到 owner 的本地坐标系
        Vector diff = other.position - owner.transform.position;
        float localX = Vector.Dot(diff, owner.transform.right);
        float localY = Vector.Dot(diff, owner.transform.forward);

        if (MathF.Abs(localX) > width / 2f || MathF.Abs(localY) > length / 2f)
            return false;

        // other 必须朝向矩形中心
        float dot = Vector.Dot(other.forward, owner.transform.forward);
        return localY > 0 ? dot < 0 : dot > 0;
    }

    public virtual bool IsAffecting(Player other)
    {
        return false;
    }

    /// <summary>默认实现不区分档位：生效视为普通成功，不生效视为失败。</summary>
    public virtual ContestResult Contest(Player other)
    {
        return IsAffecting(other) ? ContestResult.Success : ContestResult.Failure;
    }
    public virtual void SpendStamina(Player other)
    {
        owner.SpendStamina(SelfStaminaCost);
        other.SpendStamina(OtherStaminaCost);
    }
}

public class CircleCollider : ICollider
{
    private bool isEnabled = false;
    public Player owner;
    Player ICollider.Owner => owner;
    public float radius;
    public virtual float MovementCostPenalty => 0f;

    public CircleCollider(Player owner, float radius)
    {
        this.owner = owner;
        this.radius = radius;
        this.isEnabled = true;
    }

    public void Enable() => isEnabled = true;
    public void Disable() => isEnabled = false;
    public bool IsEnabled() => isEnabled;

    public bool Collide(Transform other)
    {
        if (!IsEnabled()) return false;
        return Vector.Distance(owner.transform.position, other.position) <= radius;
    }

    public virtual bool IsAffecting(Player other) => true;

    /// <summary>身体碰撞永远挡路（普通成功）。</summary>
    public virtual ContestResult Contest(Player other) => ContestResult.Success;

    public void SpendStamina(Player other)
    {
        // Body collision does not spend stamina.
    }
}

public class ScreenCollider : ContestCollider
{
    public override float MovementCostPenalty => 5f;

    public ScreenCollider(Player owner, float width, float length)
        // 规则书4.3.4：卡位者（掩护者）消耗1点体力，抢位者（经过者）消耗2点体力
        : base(owner, width, length, EAbility.Physicality, EAbility.Physicality, 1, 2)
    {
    }

    public override bool IsAffecting(Player other)
    {
        var result = Contest(other);
        return result == ContestResult.Success || result == ContestResult.CriticalSuccess;
    }

    /// <summary>卡位/抢位对抗拼点（携带阶段标识，供卡位精英等被动识别）。</summary>
    public override ContestResult Contest(Player other)
    {
        if (other.side == owner.side) return ContestResult.Failure;
        return owner.MakeContestWithDefenseFocusPenalty(other, EAbility.Physicality, EAbility.Physicality, MatchManager.PhasePositionContest);
    }
}

/// <summary>防守重心“卡位”：与掩护同样进行对抗拼点，但不触发强硬掩护的附加效果。</summary>
public class BoxOutCollider : ContestCollider
{
    public BoxOutCollider(Player owner, float width, float length)
        : base(owner, width, length, EAbility.Physicality, EAbility.Physicality, 1, 2)
    {
    }

    public override float MovementCostPenalty => 0f;
}

public class ContestCollider : BoxCollider
{
    public EAbility myAbility;
    public EAbility otherAbility;

    public ContestCollider(Player owner, float width, float length, EAbility myAbility, EAbility otherAbility, int selfStaminaCost = 1, int otherStaminaCost = 1)
        : base(owner, width, length)
    {
        this.myAbility = myAbility;
        this.otherAbility = otherAbility;
        this.SelfStaminaCost = selfStaminaCost;
        this.OtherStaminaCost = otherStaminaCost;
    }

    public override bool IsAffecting(Player other)
    {
        if(other != owner.matchup) return false;

        var result = owner.MakeContestWithDefenseFocusPenalty(other, myAbility, otherAbility);
        return result == ContestResult.Success || result == ContestResult.CriticalSuccess;
    }
}

public class DefendCollider : BoxCollider
{
    public DefendCollider(Player owner, float width, float length)
        : base(owner, width, length)
    {
        SelfStaminaCost = 0;
        OtherStaminaCost = 0;
    }

    public override bool IsAffecting(Player other)
    {
        var result = Contest(other);
        return result == ContestResult.Success || result == ContestResult.CriticalSuccess;
    }

    /// <summary>
    /// 规则书4.3.2/4.3.6盯防拼点：横移 vs 持球者控球 / 无球者速度。
    /// 返回原始拼点结果供移动结算区分：
    /// 大成功=抢断（仅持球者，见MoveSkill），普通成功=停止移动并失去加速标记，失败=继续移动。
    /// </summary>
    public override ContestResult Contest(Player other)
    {
        if (other != owner.matchup) return ContestResult.Failure;

        EAbility otherAbility = other.hasBall ? EAbility.Handling : EAbility.Speed;
        return owner.MakeContestWithDefenseFocusPenalty(other, EAbility.Lateral, otherAbility);
    }
}
