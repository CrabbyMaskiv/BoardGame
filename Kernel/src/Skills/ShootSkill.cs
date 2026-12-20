using System;
using System.Collections.Generic;
using BoardGame.Buffs;

namespace BoardGame;

public struct ShootResult
{
    public bool made;
    public bool airball;
    public Player blocker, fouler;
}

public struct ShotDefenseResult
{
    public Player blocker, fouler;
    public bool success;
    public List<AttributeModifier<int>> blockModifiers;
}

/// <summary>
/// 投篮检定的阶段标识：作为 message 传给修饰器求值，
/// 供挂在 shooting 上的 ContextualAttributeModifier 判断自己在哪个阶段生效。
/// </summary>
public class ShootSkill : ISkill
{
    private const int AirballMargin = 14;
    /// <summary>封盖拼点检定阶段</summary>
    public const string PhaseBlockContest = "BlockContest";
    /// <summary>和投篮难度比较的命中检定阶段</summary>
    public const string PhaseShotRoll = "ShotRoll";

    private readonly Player _player;
    private ISkill? queuedSkill;

    public float BaseMobilityCost { get; } = 2f; // 规则书4.3.1：投篮消耗2点行动力、1点体力
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    public IReadOnlyList<SkillParameter> Parameters { get; } = Array.Empty<SkillParameter>();

    internal ShootSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
    }

    #region 注册器：仅把修饰器挂到 shooting 上，生命周期由调用方（技能自己的Refresh）管理

    /// <summary>将一个修饰器挂到 shooting 属性上。
    /// 生命周期（何时 Remove）由调用方技能自己在 Refresh 中处理，ShootSkill 不统一管理。</summary>
    public void AttachModifier(AttributeModifier<int> modifier)
    {
        _player.shooting.AddModifier(modifier);
    }

    #endregion

    #region 可行性 & 使用拆分
    public bool CanShoot()
    {
        if (_player.isShooting)
        {
            LastFailReason = _player.name + " already has a queued shot";
            return false;
        }
        if (_player.isPassing)
        {
            LastFailReason = _player.name + " cannot shoot while passing";
            return false;
        }
        if (!_player.hasBall)
        {
            LastFailReason = _player.name + " does not have the ball";
            return false;
        }
        return true;
    }

    public bool Feasible()
    {
        if (!CanShoot()) return false;
        if (_player.mobility < MobilityCost.GetModifiedValue())
        {
            LastFailReason = _player.name + " insufficient mobility";
            return false;
        }
        LastFailReason = "";
        return true;
    }

    public void ExecuteShot(bool spendDefaultResources = true, ISkill? source = null)
    {
        if (!CanShoot()) return;
        if (spendDefaultResources)
        {
            _player.SpendMobility(MobilityCost.GetModifiedValue());
            _player.SpendStamina(1);
        }
        queuedSkill = source;
        _player.isShooting = true;
    }

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (args.Length != 0) return;
        ExecuteShot(spendDefaultResources: true);
    }
    #endregion

    public virtual ShotDefenseResult ResolveDefense()
    {
        var matchManager = MatchManager.Instance;
        var blockModifiers = new List<AttributeModifier<int>>();
        Player blocker = null, fouler = null;
        bool success = false;

        foreach (var defender in matchManager.GetOpponents(_player))
        {
            if (defender == null)
                continue;

            var contestModifier = defender.OnContestShot(_player);
            if (contestModifier != null)
            {
                _player.shooting.AddModifier(contestModifier);
                blockModifiers.Add(contestModifier);
            }

            ContestResult blockResult = defender.OnBlockShot(_player, PhaseBlockContest);
            switch (blockResult)
            {
                case ContestResult.CriticalSuccess:
                    if (blocker == null)
                    {
                        blocker = defender;
                        Console.WriteLine($"{defender.name} blocks the shot! Possession changes");
                    }
                    success = true;
                    break;
                case ContestResult.CriticalFailure:
                    // 大失败：不影响命中结果，但投篮犯规；多个大失败者仅第一个视为犯规
                    if (fouler == null)
                    {
                        fouler = defender;
                        Console.WriteLine($"{defender.name} fouls the shot!");
                    }
                    break;
                case ContestResult.Failure:
                    // 普通失败：不影响命中结果，也不清除之前的"打铁"判定
                    break;
                case ContestResult.Success:
                    // 普通成功：投篮打铁
                    success = true;
                    break;
            }
        }

        return new ShotDefenseResult
        {
            blocker = blocker,
            fouler = fouler,
            success = success,
            blockModifiers = blockModifiers
        };
    }

    public virtual ShootResult Resolve()
    {
        Console.WriteLine($"\n{_player.name} preparing to shoot...");

        // ── 场景1：封盖拼点检定（以 PhaseBlockContest 为 message 求值，
        //    挂在 shooting 上的 ContextualAttributeModifier 自行决定是否生效）──
        var defenseResult = ResolveDefense();

        bool made = false;
        bool airball = false;

        if (defenseResult.blocker == null)
        {
            // ── 场景2：命中难度检定（以 PhaseShotRoll 为 message 求值）────────
            int difficulty = MatchManager.Instance.GetShotDifficulty(_player);
            var roll = _player.DiceValueD20(EAbility.Shooting, PhaseShotRoll);
            int margin = roll.GetModifiedValue(PhaseShotRoll) - difficulty;
            made = margin >= 0;
            airball = margin <= -AirballMargin;
        }

        foreach (var mod in defenseResult.blockModifiers)
        {
            _player.shooting.RemoveModifier(mod);
        }

        // 注意：外部技能通过 AttachModifier 挂上的 ContextualAttributeModifier，
        // 其生命周期由各技能自己的 Refresh() 负责 Remove（谁挂谁清理）。

        if (airball)
        {
            Console.WriteLine($"{_player.name} shoots an airball. Possession changes immediately");
            _player.OnShotResolved.Invoke(false);
            return new ShootResult { airball = true };
        }

        if (defenseResult.blocker != null)
        {
            _player.OnShotResolved.Invoke(false);
            return new ShootResult { made = false, blocker = defenseResult.blocker, fouler = defenseResult.fouler };
        }

        if (defenseResult.success)
        {
            made = false;
        }

        if (made)
        {
            Console.WriteLine($"{_player.name} scores! Possession changes");
        }
        else
        {
            Console.WriteLine($"{_player.name} misses");
        }

        _player.OnShotResolved.Invoke(made);
        return new ShootResult { made = made, blocker = defenseResult.blocker, fouler = defenseResult.fouler };
    }

    internal void CancelPendingShot()
    {
        // An immediate steal skips the normal end-of-turn skill cleanup.
        queuedSkill?.Refresh();
        Refresh();
    }

    public void Refresh()
    {
        queuedSkill = null;
        _player.isShooting = false;
        // 注意：turn级修饰器由调用方技能自己的 Refresh() 移除
        // （例如 FindRhythmSkill.Refresh 负责 Remove 自己的找节奏修饰器）
    }
}
