using System;
using System.Collections.Generic;
using BoardGame;
using BoardGame.Buffs;

namespace BoardGame;

#region 枚举与辅助类

public enum EAbility
{
    Shooting,
    Vertical,
    Lateral,
    Physicality,
    Handling,
    Speed
}

public enum EDefenseFocus
{
    Mark,
    BoxOut,
    Help,
    Gamble
}

public class SpeedUpMarker
{
    public float angle;

    public SpeedUpMarker(float angle)
    {
        this.angle = angle;
    }
}

/// <summary>
/// 拼点结果：大成功/普通成功/普通失败/大失败
/// </summary>
public enum ContestResult
{
    CriticalSuccess,  // 大成功 (diff >= 8)
    Success,          // 普通成功 (diff > 0)
    Failure,          // 普通失败 (diff > -8)
    CriticalFailure   // 大失败 (diff <= -8)
}

#endregion

public class Player
{
    public const float defendColliderWidth = 11f;
    public const float defendColliderLength = 8f;
    public const int playerMaxMobility = 5;
    public const float playerShootMobility = 2f;
    public const float playerBlockMobility = 1f;
    public const float playerPassMobility = 1f;
    public const float screenColliderWidth = 6f;
    public const float screenColliderLength = 5f;
    public const float screenMovementCostPenalty = 5f;
    public const float playerBodyRadius = 1.5f;
    public const float playerAccelerateMobility = 1f;
    public const float playerChangeDirectionMobility = 1f;
    public const float playerStopMobility = 1f;

    public string name = "";

    #region 状态字段

    public int side { get; private set; }
    public bool isShooting;
    public bool isBlocking { get; private set; }
    public bool isPassing;
    public bool hasBall { get; private set; }
    public int offBalanceCount { get; private set; }
    public Transform transform;
    public Player matchup;
    public ICollider defendCollider;
    public ICollider boxOutCollider;
    public ICollider bodyCollider;
    public List<ICollider> colliders = new();
    private AttributeModifier<int> speedUpSpeedModifier;
    private AttributeModifier<int> speedUpShotModifier;

    #endregion

    #region 移动相关

    public int mobility { get; private set; }
    public int maxMobility { get; private set; }
    public int mobilitySpentThisTurn { get; private set; }
    public bool hasMovedThisTurn { get; private set; }
    public SpeedUpMarker speedUpMarker;
    public List<Vector> movementTrail = new();
    public List<float> movementTrailCostFactors = new();
    private readonly HashSet<EDefenseFocus> activeDefenseFoci = new() { EDefenseFocus.Mark };
    public IReadOnlyCollection<EDefenseFocus> ActiveDefenseFoci => activeDefenseFoci;

    #endregion

    #region 事件触发

    public Trigger onStartOffenseTurn = new();
    public Trigger onEndOffenseTurn = new();
    public Trigger onStartDefenseTurn = new();
    public Trigger onEndDefenseTurn = new();
    public Trigger onStartDefense = new();
    public Trigger onEndDefense = new();
    public Trigger onStartOffense = new();
    public Trigger onEndOffense = new();

    public Trigger<float> OnAccelerate = new();
    public Trigger<float> OnChangeDirection = new();
    public Trigger OnStop = new();

    /// <summary>
    /// 接到传球时触发
    /// </summary>
    public Trigger OnCatch = new();

    /// <summary>传球结算完成后触发（无论结果，含被抢断/出界）。</summary>
    public Trigger OnPassResolved = new();

    /// <summary>投篮结算完成后触发（参数为是否命中；无论结果都会触发）。</summary>
    public Trigger<bool> OnShotResolved = new();

    /// <summary>
    /// 开始移动（运球）时触发（在MoveSkill.Use真正开始之前触发）
    /// </summary>
    public Trigger OnStartDribble = new();

    #endregion

    #region 能力与数值

    public Attribute<int> shooting;
    public Attribute<int> vertical;
    public Attribute<int> lateral;
    public Attribute<int> physicality;
    public Attribute<int> handling;
    public Attribute<int> speed;

    #endregion

    #region 体力与熟练度

    public Attribute<int> staminaMax;
    public int stamina { get; private set; }

    #endregion

    #region 技能

    public MoveSkill Move { get; init; }
    public MatchupSkill Matchup { get; init; }
    public ShootSkill Shoot { get; init; }
    public ContestedShotSkill ContestedShot { get; init; }
    public FindRhythmSkill FindRhythm { get; init; }
    public BlockSkill Block { get; init; }
    public PassSkill Pass { get; init; }
    public PassSkill? PendingPass { get; private set; }
    public ScreenSkill Screen { get; init; }
    public StealSkill Steal { get; init; }
    public AccelerateSkill Accelerate { get; init; }
    public ChangeDirectionSkill ChangeDirection { get; init; }
    public StopSkill Stop { get; init; }
    public Dictionary<string, ISkill> CustomSkills { get; } = new();

    public void AddCustomSkill(string name, ISkill skill) => CustomSkills[name] = skill;
    public ISkill GetCustomSkill(string name) => CustomSkills.TryGetValue(name, out var skill) ? skill : null;

    /// <summary>有对应控制台命令的内置技能（供快照文件枚举）。</summary>
    public IEnumerable<(string Command, ISkill Skill)> CommandableSkills()
    {
        yield return ("move", Move);
        yield return ("pass", Pass);
        yield return ("shoot", Shoot);
        yield return ("block", Block);
        yield return ("screen", Screen);
        yield return ("steal", Steal);
        yield return ("matchup", Matchup);
        yield return ("accelerate", Accelerate);
        yield return ("changedirection", ChangeDirection);
        yield return ("stop", Stop);
    }

    #region Buff 集中管理

    private readonly List<IBuff> _buffs = new();
    private readonly List<(IBuff buff, int turnsLeft)> _timedBuffs = new();

    /// <summary>当前挂载在球员身上的所有 buff（被动与限时均包含，集中管理）。</summary>
    public IReadOnlyList<IBuff> Buffs => _buffs;

    /// <summary>距离自动移除还有多少次 RefreshAll；无计时器时返回 null。</summary>
    public int? GetBuffTurnsLeft(IBuff buff)
    {
        foreach (var entry in _timedBuffs)
            if (ReferenceEquals(entry.buff, buff)) return entry.turnsLeft;
        return null;
    }

    /// <summary>挂载永久buff（如被动技能）。重复挂载同一实例会被忽略。</summary>
    public void AddBuff(IBuff buff)
    {
        if (_buffs.Contains(buff)) return;
        _buffs.Add(buff);
        buff.Attach(this);
    }

    /// <summary>挂载限时buff：经过 turns 个回合（每次RefreshAll计一回合）后自动移除。</summary>
    public void AddBuff(IBuff buff, int turns)
    {
        if (_buffs.Contains(buff)) return;
        _buffs.Add(buff);
        buff.Attach(this);
        _timedBuffs.Add((buff, turns));
    }

    public void RemoveBuff(IBuff buff)
    {
        if (!_buffs.Remove(buff)) return;
        _timedBuffs.RemoveAll(t => t.buff == buff);
        buff.Detach(this);
    }

    /// <summary>查找身上第一个类型为T的buff，没有则返回null。</summary>
    public T? GetBuff<T>() where T : class, IBuff
    {
        foreach (var buff in _buffs)
            if (buff is T typed) return typed;
        return null;
    }

    #endregion

    public void RefreshAll()
    {
        // 限时buff回合倒数：到期的移除（在技能Refresh之前，避免新挂的buff被立刻结算）
        for (int i = _timedBuffs.Count - 1; i >= 0; i--)
        {
            var entry = _timedBuffs[i];
            entry.turnsLeft--;
            if (entry.turnsLeft <= 0)
            {
                _timedBuffs.RemoveAt(i);
                if (_buffs.Remove(entry.buff))
                    entry.buff.Detach(this);
            }
            else
            {
                _timedBuffs[i] = entry;
            }
        }

        Move.Refresh();
        Matchup.Refresh();
        Shoot.Refresh();
        ContestedShot.Refresh();
        FindRhythm.Refresh();
        Block.Refresh();
        Pass.Refresh();
        Screen.Refresh();
        Steal.Refresh();
        Accelerate.Refresh();
        ChangeDirection.Refresh();
        Stop.Refresh();
        foreach (var skill in CustomSkills.Values)
            skill.Refresh();
        ClearSpeedUpMarker();
    }

    #endregion

    #region 构造函数

    public Player(string name, int shooting, int vertical, int lateral, int physicality, int handling, int speed, int staminaMax, int maxMobility = 5)
    {
        this.name = name;
        this.shooting = new Attribute<int>(shooting);
        this.vertical = new Attribute<int>(vertical);
        this.lateral = new Attribute<int>(lateral);
        this.physicality = new Attribute<int>(physicality);
        this.handling = new Attribute<int>(handling);
        this.speed = new Attribute<int>(speed);
        this.staminaMax = new Attribute<int>(staminaMax);
        this.stamina = staminaMax;
        this.maxMobility = maxMobility;
        this.mobility = maxMobility;
        Move = new MoveSkill(this);
        Matchup = new MatchupSkill(this);
        Shoot = new ShootSkill(this);
        ContestedShot = new ContestedShotSkill(this);
        FindRhythm = new FindRhythmSkill(this);
        Block = new BlockSkill(this);
        Pass = new PassSkill(this);
        Screen = new ScreenSkill(this);
        Steal = new StealSkill(this);
        Accelerate = new AccelerateSkill(this);
        ChangeDirection = new ChangeDirectionSkill(this);
        Stop = new StopSkill(this);
        defendCollider = new DefendCollider(this, defendColliderWidth, defendColliderLength);
        this.colliders.Add(defendCollider);
        boxOutCollider = new BoxOutCollider(this, screenColliderWidth, screenColliderLength);
        this.colliders.Add(boxOutCollider);
        bodyCollider = new CircleCollider(this, playerBodyRadius * 2);
        this.colliders.Add(bodyCollider);
        bodyCollider.Enable();
    }

    #endregion

    #region 状态设置

    internal void SetSide(int side) => this.side = side;
    public void AddOffBalance(int count) => offBalanceCount += count;
    public void SetBlocking(bool value) => isBlocking = value;
    public void SetHasBall(bool value) => hasBall = value;
    public void SetPassing(bool value)
    {
        isPassing = value;
        if (!value) PendingPass = null;
    }

    internal void BeginPass(PassSkill skill)
    {
        PendingPass = skill;
        isPassing = true;
    }

    public bool HasDefenseFocus(EDefenseFocus focus) => activeDefenseFoci.Contains(focus);

    public void SetDefenseFocus(EDefenseFocus focus, bool enabled)
    {
        if (enabled)
            activeDefenseFoci.Add(focus);
        else
            activeDefenseFoci.Remove(focus);
        ApplyDefenseFocus();
    }

    private void ApplyDefenseFocus()
    {
        defendCollider.Disable();
        boxOutCollider.Disable();

        if (side == MatchManager.Instance.currentOffenseSide)
            return;

        if (HasDefenseFocus(EDefenseFocus.Mark))
            defendCollider.Enable();
        if (HasDefenseFocus(EDefenseFocus.BoxOut))
            boxOutCollider.Enable();
    }

    public void SetSpeedUpMarker(float angle)
    {
        // 背身模式下无法获得加速标记（规则书5.6进入背身模式）
        if (GetBuff<BoardGame.Buffs.PostUpModeBuff>() != null)
        {
            Console.WriteLine(name + " cannot gain speed-up marker in post-up mode");
            return;
        }
        speedUpMarker = new SpeedUpMarker(angle);
        ApplySpeedUpSpeedModifier();
        ApplySpeedUpShotModifier();
    }
    public void SetSpeedUpMarkerAngle(float angle)
    {
        if (speedUpMarker == null) return;
        speedUpMarker.angle = angle;
    }

    public void ClearSpeedUpMarker()
    {
        speedUpMarker = null;
        RemoveSpeedUpSpeedModifier();
        RemoveSpeedUpShotModifier();
    }

    private void ApplySpeedUpSpeedModifier()
    {
        if (speedUpSpeedModifier != null) return;
        speedUpSpeedModifier = new AttributeModifier<int>("Speed up bonus", 1);
        speed.AddModifier(speedUpSpeedModifier);
    }

    private void RemoveSpeedUpSpeedModifier()
    {
        if (speedUpSpeedModifier == null) return;
        speed.RemoveModifier(speedUpSpeedModifier);
        speedUpSpeedModifier = null;
    }

    // 快攻标记带来的投篮命中惩罚：只在 ShotRoll 命中检定阶段生效 -2，
    // 由 ShootSkill.Resolve 以 ShootSkill.PhaseShotRoll 为 message 求值时触发。
    private void ApplySpeedUpShotModifier()
    {
        if (speedUpShotModifier != null) return;
        var modifier = new ContextualAttributeModifier<int>("Speed modifier", 0);
        modifier.SetContextValue(ShootSkill.PhaseShotRoll, -2);
        speedUpShotModifier = modifier;
        shooting.AddModifier(speedUpShotModifier);
    }

    private void RemoveSpeedUpShotModifier()
    {
        if (speedUpShotModifier == null) return;
        shooting.RemoveModifier(speedUpShotModifier);
        speedUpShotModifier = null;
    }

    internal void StartTurnMobility(int value)
    {
        maxMobility = value;
        mobility = value;
        mobilitySpentThisTurn = 0;
        hasMovedThisTurn = false;
    }

    /// <summary>
    /// 回合开始时结算失衡：扣减对应行动力，然后清除失衡
    /// </summary>
    public void ApplyOffBalancePenalty()
    {
        if (offBalanceCount > 0)
        {
            // 失衡实际扣减也算本回合消耗；扣至零为止，不统计溢出的失衡。
            SpendMobility(Math.Min(Math.Max(0, mobility), offBalanceCount));
            Console.WriteLine($"{name} has {offBalanceCount} off-balance, mobility reduced to {mobility:F1}");
            offBalanceCount = 0;
        }
    }

    /// <summary>
    /// 消耗行动力。消耗只以整数计：不足整数的部分上取整（规则书规定移动消耗上取整）。
    /// </summary>
    internal void SpendMobility(float value)
    {
        int cost = (int)Math.Ceiling(value);
        mobility -= cost;
        mobilitySpentThisTurn += cost;
    }
    public void MarkMoved(){
        hasMovedThisTurn = true;
    }

    public void AddMovementTrailPoint(Vector point, float costFactor)
    {
        if (movementTrail.Count == 0 || Vector.Distance(movementTrail[^1], point) > 0.01f)
        {
            movementTrail.Add(point);
            movementTrailCostFactors.Add(costFactor);
        }
    }

    public void ClearMovementTrail()
    {
        movementTrail.Clear();
        movementTrailCostFactors.Clear();
    }
    #endregion

    #region 能力访问

    public Attribute<int> GetAbility(EAbility ability) => ability switch
    {
        EAbility.Shooting => shooting,
        EAbility.Vertical => vertical,
        EAbility.Lateral => lateral,
        EAbility.Physicality => physicality,
        EAbility.Handling => handling,
        EAbility.Speed => speed,
        _ => throw new ArgumentException($"Unknown ability: {ability}")
    };

    #endregion

    #region 体力系统

    public int GetStaminaPenalty()
    {
        int max = staminaMax.GetModifiedValue();
        if (stamina == 0) return -2;
        if (stamina * 3 <= max) return -1;
        return 0;
    }

    public void SpendStamina(int amount)
    {
        stamina = Math.Max(0, stamina - amount);
    }

    public void RecoverStamina(int amount)
    {
        stamina = Math.Min(staminaMax.GetModifiedValue(), stamina + amount);
    }

    #endregion

    #region 检定与拼点

    /// <summary>
    /// 构建带有熟练度和体力惩罚的临时 Attribute
    /// </summary>
    internal int AbilityModifier(EAbility ability, string phase) =>
        BuildModifiedAbility(ability).GetModifiedValue(phase);

    private Attribute<int> BuildModifiedAbility(EAbility ability)
    {
        var attr = GetAbility(ability);
        var temp = new Attribute<int>(attr.Value);

        foreach (var mod in attr.GetModifiers())
        {
            temp.AddModifier(mod);
        }

        int penalty = GetStaminaPenalty();
        if (penalty != 0)
        {
            temp.AddModifier(new AttributeModifier<int>("Stamina penalty", penalty));
        }

        return temp;
    }

    /// <summary>
    /// 进行检定
    /// </summary>
    /// <summary>
    /// 进行拼点用掷骰（2d6）。message 为上下文信息（如 ShootSkill 的检定阶段），
    /// 会透传给所有修饰器，供 ContextualAttributeModifier 决定本次生效值。
    /// </summary>
    public Attribute<int> DiceValue(EAbility ability, string message = null)
    {
        return DiceValue(ability, message, DiceManager.Instance.Roll2D6());
    }

    /// <summary>检定专用：掷一个 20 面骰（规则书：检定 = d20 + 修正值 vs 检定难度；拼点仍为 2d6）。</summary>
    public Attribute<int> DiceValueD20(EAbility ability, string message = null)
    {
        return DiceValue(ability, message, DiceManager.Instance.Roll1D20());
    }

    private Attribute<int> DiceValue(EAbility ability, string message, int baseRoll)
    {
        var modifiedAbility = BuildModifiedAbility(ability);
        var result = new Attribute<int>(baseRoll);
        result.AddModifier(new AttributeModifier<int>("Base ability modifier", modifiedAbility.Value));
        foreach(var modifier in modifiedAbility.GetModifiers()){
            result.AddModifier(modifier);
        }
        Console.WriteLine(this.name + " made " + ability + " check, result: " + result.GetModifiedValue(message));
        foreach(var modifier in result.GetModifiers()){
            Console.WriteLine("    +" + modifier.GetValue(message) + " " + modifier.info);
        }
        return result;
    }

    public bool Check(EAbility ability, int difficulty, string message = null)
    {
        var myCheck = DiceValueD20(ability, message);
        return myCheck.GetModifiedValue(message) >= difficulty;

    }
    public int GetActiveDefenseFocusCount()
    {
        return activeDefenseFoci.Count;
    }

    public ContestResult MakeContest(Player other, EAbility myAbility, EAbility otherAbility, string message = null)
    {
        int myvalue, otherValue;
        do{
            var myCheck = DiceValue(myAbility, message);
            myvalue = myCheck.GetModifiedValue(message);
            var otherCheck = other.DiceValue(otherAbility, message);
            otherValue = otherCheck.GetModifiedValue(message);
            Console.WriteLine(this.name + " contests " + other.name + ", result: " + (myvalue - otherValue));
        }while(myvalue == otherValue);
        int diff = myvalue - otherValue;
        if (diff >= 8) return ContestResult.CriticalSuccess;
        if (diff > 0) return ContestResult.Success;
        if (diff <= -8) return ContestResult.CriticalFailure;
        return ContestResult.Failure;
    }

    /// <summary>
    /// 带多防守重心惩罚的拼点。message为上下文标识（如卡位拼点），供被动buff区分检定场景。
    /// </summary>
    public ContestResult MakeContestWithDefenseFocusPenalty(Player other, EAbility myAbility, EAbility otherAbility, string message = null)
    {
        int myvalue, otherValue;
        do{
            var myCheck = DiceValue(myAbility, message);
            int focusCount = GetActiveDefenseFocusCount();
            if (focusCount > 1)
            {
                int penalty = -(focusCount - 1);
                myCheck.AddModifier(new AttributeModifier<int>("Multiple defense focus penalty", penalty));
            }
            myvalue = myCheck.GetModifiedValue(message);
            var otherCheck = other.DiceValue(otherAbility, message);
            otherValue = otherCheck.GetModifiedValue(message);
            Console.WriteLine(this.name + " contests " + other.name + ", result: " + (myvalue - otherValue));
        }while(myvalue == otherValue);
        int diff = myvalue - otherValue;
        if (diff >= 8) return ContestResult.CriticalSuccess;
        if (diff > 0) return ContestResult.Success;
        if (diff <= -8) return ContestResult.CriticalFailure;
        return ContestResult.Failure;
    }

    #endregion

    #region 辅助方法

    private static float AngleDiff(float a, float b)
    {
        float diff = a - b;
        while (diff > MathF.PI) diff -= 2 * MathF.PI;
        while (diff < -MathF.PI) diff += 2 * MathF.PI;
        return MathF.Abs(diff);
    }

    #endregion

    #region 回调

    public void OnStartOffense()
    {
        onStartOffense.Invoke();
    }
    public void OnEndOffense()
    {
        onEndOffense.Invoke();
    }
    public void OnStartDefense()
    {
        onStartDefense.Invoke();
        ApplyDefenseFocus();
    }
    public void OnEndDefense()
    {
        onEndDefense.Invoke();
        defendCollider.Disable();
        boxOutCollider.Disable();
    }
    public void OnStartOffenseTurn()
    {
        onStartOffenseTurn.Invoke();
    }
    public void OnEndOffenseTurn()
    {
        onEndOffenseTurn.Invoke();
        ClearMovementTrail();
    }
    public void OnStartDefenseTurn()
    {
        onStartDefenseTurn.Invoke();
    }
    public void OnEndDefenseTurn()
    {
        onEndDefenseTurn.Invoke();
        ClearMovementTrail();
    }
    /// <summary>
    /// 规则书4.3.1封盖：摸高 vs 投篮者的摸高拼点；
    /// 3英尺内无惩罚；此后每额外3英尺，封盖摸高再承受-1修正。
    /// </summary>
    internal bool CanContestBlock(Player shooter) => isBlocking && matchup == shooter;

    public ContestResult OnBlockShot(Player shooter, string message = null)
    {
        if (!CanContestBlock(shooter))
            return ContestResult.Failure;

        float distance = Vector.Distance(transform.position, shooter.transform.position);
        int penaltyValue = BlockSkill.GetDistancePenalty(distance);
        AttributeModifier<int> distancePenalty = null;
        if (penaltyValue != 0)
        {
            distancePenalty = new AttributeModifier<int>("Block distance modifier", penaltyValue);
            vertical.AddModifier(distancePenalty);
        }

        try
        {
            Console.WriteLine($"{name} attempts to block (distance: {distance:F1}, penalty: {penaltyValue})");
            return MakeContest(shooter, EAbility.Vertical, EAbility.Vertical, message);
        }
        finally
        {
            if (distancePenalty != null)
                vertical.RemoveModifier(distancePenalty);
        }
    }
    public ContestResult OnStealPass(Player passer, Player target, float distanceToPassLine, bool applyDefenseFocusPenalty)
    {
        float distanceToPasser = Vector.Distance(transform.position, passer.transform.position);
        AttributeModifier<int> nearbyPenalty = null;

        // 规则书4.3.3：防守者距离传球者过近（<5英尺）获得-2修正
        if (distanceToPasser < 5f)
        {
            int penaltyValue = -2;
            nearbyPenalty = new AttributeModifier<int>("Defender too close to passer", penaltyValue);
            lateral.AddModifier(nearbyPenalty);
        }
        try
        {
            return applyDefenseFocusPenalty
                ? MakeContestWithDefenseFocusPenalty(passer, EAbility.Lateral, EAbility.Handling)
                : MakeContest(passer, EAbility.Lateral, EAbility.Handling);
        }
        finally
        {
            if (nearbyPenalty != null)
                lateral.RemoveModifier(nearbyPenalty);
        }
    }
    public AttributeModifier<int> OnContestShot(Player shooter)
    {
        if (matchup != shooter)
            return null;

        float distance = Vector.Distance(transform.position, shooter.transform.position);
        if (distance > Block.blockRange)
            return null;

        return new AttributeModifier<int>($"{name} block contest", Block.blockEffect);
    }
    #endregion
}
