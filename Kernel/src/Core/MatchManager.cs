using System;
using System.Linq;
using System.Collections.Generic;

namespace BoardGame;

public class MatchManager
{
    private static readonly Lazy<MatchManager> _instance = new(() => new MatchManager());
    public static MatchManager Instance => _instance.Value;
    private readonly GameState state;
    private IGameInteraction interaction;
    private readonly TurnEngine turnEngine;

    // 保留既有日志调用写法；此属性将其路由到可替换的交互端口，而非 System.Console。
    private IGameInteraction Console => interaction;

    public event Action<GameEvent>? EventOccurred;

    public int currentOffenseSide { get => state.CurrentOffenseSide; set => state.CurrentOffenseSide = value; }
    public int currentTurnSide { get => state.CurrentTurnSide; set => state.CurrentTurnSide = value; }
    public const int NormalOffenseShotClock = 16;
    public const int FastBreakShotClock = 24;
    public int ShotClock { get => state.ShotClock; private set => state.ShotClock = value; }

    public Player[][] Players => state.Players;

    /// <summary>两队比分，下标0=Team A，1=Team B</summary>
    public int[] Score => state.Score;

    private MatchManager() : this(new GameState(), new ConsoleGameInteraction(), new TurnEngine())
    {
    }

    internal MatchManager(GameState state, IGameInteraction interaction, TurnEngine turnEngine)
    {
        this.state = state ?? throw new ArgumentNullException(nameof(state));
        this.interaction = interaction ?? throw new ArgumentNullException(nameof(interaction));
        this.turnEngine = turnEngine ?? throw new ArgumentNullException(nameof(turnEngine));
    }

    private void Publish(GameEvent gameEvent) => EventOccurred?.Invoke(gameEvent);

    /// <summary>Configure the input/output port before starting this process's match.</summary>
    internal void SetInteraction(IGameInteraction value)
    {
        interaction = value ?? throw new ArgumentNullException(nameof(value));
    }

    public void SetPlayerCounts(int offenseCount, int defenseCount)
    {
        Players[0] = new Player[Math.Max(0, offenseCount)];
        Players[1] = new Player[Math.Max(0, defenseCount)];
    }

    public IEnumerable<Player> GetOpponents(Player player)
    {
        return Players[1 - player.side];
    }

    #region 流程控制
    
    public void InitMatch(){

    }

    private int PerformJumpBall()
    {
        interaction.WriteLine("=== Jump Ball ===");
        string input = interaction.Prompt($"Team A - select player number (0-{Players[0].Length - 1}) [default: 0]: ");
        int playerA = interaction is IMatchSetupPolicy setupA ? setupA.SelectJumper(this, 0)
            : string.IsNullOrWhiteSpace(input) ? 0 : int.Parse(input);
        
        input = interaction.Prompt($"Team B - select player number (0-{Players[1].Length - 1}) [default: 0]: ");
        int playerB = interaction is IMatchSetupPolicy setupB ? setupB.SelectJumper(this, 1)
            : string.IsNullOrWhiteSpace(input) ? 0 : int.Parse(input);

        Player jumperA = Players[0][playerA];
        Player jumperB = Players[1][playerB];

        interaction.WriteLine($"{jumperA.name} (Team A) vs {jumperB.name} (Team B) - Jump Ball contest");

        while (true)
        {
            var rollA = jumperA.DiceValue(EAbility.Vertical);
            var rollB = jumperB.DiceValue(EAbility.Vertical);
            int valueA = rollA.GetModifiedValue();
            int valueB = rollB.GetModifiedValue();

            interaction.WriteLine($"{jumperA.name}: {valueA}, {jumperB.name}: {valueB}");

            if (valueA > valueB)
            {
                interaction.WriteLine("Team A wins the jump ball");
                return 0;
            }
            else if (valueB > valueA)
            {
                interaction.WriteLine("Team B wins the jump ball");
                return 1;
            }
            else
            {
                interaction.WriteLine("Jump ball tied, re-contest");
            }
        }
    }

    private void SetupPositions()
    {
        if (interaction is IMatchSetupPolicy setup)
        {
            var handler = setup.SetupHalfCourt(this);
            ClearBall();
            handler.SetHasBall(true);
            handler.OnCatch.Invoke();
            Console.WriteLine($"Fixed half-court setup: Team {currentOffenseSide}, handler {handler.name}");
            return;
        }

        // ============= 关键：在进入交互之前同步打印最新的回合/进攻方信息 =============
        // ConsoleCommandLoop 只在菜单循环顶部打印一次 Current Turn/Offense 行。
        // 当 ChangePossession / GiveBallTo / ResolveStealAttempt 在 proceed 流程内部
        // 直接调用 SetupPositions 时，Kernel 内部的 currentOffenseSide 已经被 SetOffenseSide
        // 更新为新值，但 CommandLoop 的菜单头还没重打 → Unity 侧 ParseTeamInfo 拿到的
        // 仍是旧值 → StartOffenseInitPosition(team) 用错球队 → 显示"进攻方是错的一侧"。
        // 所以这里先打印两行（与 CommandLoop 格式完全一致），让 Unity 先把 _currentOffenseTeam /
        // _currentTurnTeam 更新到最新，再继续下面的 Setup Positions 交互（=== Setup Positions ===
        // 行随后到达，Unity 才能用正确的 newOffenseTeam 初始化位置）。
        interaction.WriteLine($"Current Turn: Team {(currentTurnSide == 0 ? 'A' : 'B')}");
        interaction.WriteLine($"Offense: Team {(currentOffenseSide == 0 ? 'A' : 'B')}");

        interaction.WriteLine("=== Setup Positions ===");
        string input = interaction.Prompt($"Select ball handler number (0-{Players[currentOffenseSide].Length - 1}) [default: 0]: ");
        int ballHandlerIndex = string.IsNullOrWhiteSpace(input) ? 0 : int.Parse(input);
        Player ballHandler = Players[currentOffenseSide][ballHandlerIndex];

        float offenseAngle = currentOffenseSide == 0 ? 0 : MathF.PI;
        float defenseAngle = currentOffenseSide == 0 ? MathF.PI : 0;

        interaction.WriteLine("--- Offense Positioning ---");
        for (int i = 0; i < Players[currentOffenseSide].Length; i++)
        {
            Player player = Players[currentOffenseSide][i];
            if (i == ballHandlerIndex)
            {
                input = interaction.Prompt($"{player.name} (ball handler) - Y coordinate [default: 0]: ");
                float y = string.IsNullOrWhiteSpace(input) ? 0 : float.Parse(input);
                player.transform = new Transform(0, y, offenseAngle);
                Console.WriteLine($"{player.name} positioned at (0, {y})");
            }
            else
            {
                float x, y;
                float defaultX = currentOffenseSide == 0 ? 5 : -5f;
                float defaultY = -10f + i * 5f;
                
                do
                {
                    input = interaction.Prompt($"{player.name} - X coordinate [default: {defaultX:F1}]: ");
                    x = string.IsNullOrWhiteSpace(input) ? defaultX : float.Parse(input);
                    
                    if ((currentOffenseSide == 0 && x <= 0) || (currentOffenseSide == 1 && x >= 0))
                    {
                        Console.WriteLine("Error: Offensive player must be in offensive half court!");
                        continue;
                    }
                    break;
                } while (true);

                input = interaction.Prompt($"{player.name} - Y coordinate [default: {defaultY:F1}]: ");
                y = string.IsNullOrWhiteSpace(input) ? defaultY : float.Parse(input);
                player.transform = new Transform(x, y, offenseAngle);
                Console.WriteLine($"{player.name} positioned at ({x}, {y})");
            }
        }

        interaction.WriteLine("--- Defense Positioning and Matchup ---");
        for (int i = 0; i < Players[1 - currentOffenseSide].Length; i++)
        {
            Player defender = Players[1 - currentOffenseSide][i];
            float x, y;
            float defaultX = currentOffenseSide == 0 ? 10f : -10f;
            float defaultY = -10f + i * 5f;

            do
            {
                input = interaction.Prompt($"{defender.name} - X coordinate [default: {defaultX:F1}]: ");
                x = string.IsNullOrWhiteSpace(input) ? defaultX : float.Parse(input);
                
                if ((currentOffenseSide == 0 && x <= 0) || (currentOffenseSide == 1 && x >= 0))
                {
                    Console.WriteLine("Error: Defensive player must be in offensive half court!");
                    continue;
                }
                break;
            } while (true);

            input = interaction.Prompt($"{defender.name} - Y coordinate [default: {defaultY:F1}]: ");
            y = string.IsNullOrWhiteSpace(input) ? defaultY : float.Parse(input);
            defender.transform = new Transform(x, y, defenseAngle);
            Console.WriteLine($"{defender.name} positioned at ({x}, {y})");

            input = interaction.Prompt($"{defender.name} - matchup opponent number (0-{Players[currentOffenseSide].Length - 1}) [default: {i}]: ");
            int matchupIndex = string.IsNullOrWhiteSpace(input) ? Math.Min(i, Players[currentOffenseSide].Length - 1) : int.Parse(input);
            Player matchupTarget = Players[currentOffenseSide][matchupIndex];
            defender.Matchup.AssignForSetup(matchupTarget);
            Console.WriteLine($"{defender.name} is now guarding {matchupTarget.name}");
        }

        ClearBall();
        ballHandler.SetHasBall(true);
        ballHandler.OnCatch.Invoke();
        Console.WriteLine($"{ballHandler.name} has the ball");
    }

    public void StartMatch()
    {
        int winningSide = PerformJumpBall();
        currentOffenseSide = winningSide;
        currentTurnSide = winningSide;

        foreach (var player in Players[currentOffenseSide])
        {
            player.OnStartOffense();
        }
        foreach (var player in Players[1 - currentOffenseSide])
        {
            player.OnStartDefense();
        }

        // 跳球后首次进入 SetupPositions 之前打印 Current Turn / Offense，
        // 确保 Unity 侧 _currentOffenseTeam / _currentTurnTeam 与 JumpBall 结果一致，
        // 避免 StartOffenseInitPosition(teamAWins?false:true) 与这里的 winningSide 不对称。
        Console.WriteLine($"Current Turn: Team {(currentTurnSide == 0 ? 'A' : 'B')}");
        Console.WriteLine($"Offense: Team {(currentOffenseSide == 0 ? 'A' : 'B')}");

        BeginOffense(allowFastBreak: false);
    }

    /// <summary>开始一个新球权。首次跳球后必须普通落位；其余球权可选择快攻或普通进攻。</summary>
    private void BeginOffense(bool allowFastBreak, Player fastBreakBallHandler = null)
    {
        currentTurnSide = currentOffenseSide;
        string prompt = allowFastBreak
            ? "Start offense: normal (n, 16s) or fast break (f, 24s) [default: n]: "
            : "Initial offense uses normal setup (16s). Press Enter to continue: ";
        string input = interaction.Prompt(prompt).Trim().ToLowerInvariant();
        bool fastBreak = allowFastBreak && (input == "f" || input == "fast" || input == "fastbreak");

        if (fastBreak)
        {
            ClearBall();
            var ballHandler = fastBreakBallHandler ?? Players[currentOffenseSide][0];
            ballHandler.SetHasBall(true);
            ballHandler.OnCatch.Invoke();
            if (interaction is IMatchSetupPolicy setup) setup.SetupTransitionDefense(this);
            ShotClock = FastBreakShotClock;
            Publish(new OffenseStartedEvent(currentOffenseSide, true, ShotClock));
            Console.WriteLine($"Fast break starts for Team {(currentOffenseSide == 0 ? 'A' : 'B')} with {ShotClock}s");
        }
        else
        {
            SetupPositions();
            ShotClock = NormalOffenseShotClock;
            Publish(new OffenseStartedEvent(currentOffenseSide, false, ShotClock));
            Console.WriteLine($"Normal offense starts with {ShotClock}s");
        }

        StartOffenseTurn();
        currentTurnSide = currentOffenseSide;
    }
    private void StartOffenseTurn()
    {
        foreach (var player in Players[currentOffenseSide])
        {
            player.StartTurnMobility(Player.playerMaxMobility);
            player.ApplyOffBalancePenalty();
            player.RecoverStamina(1);
            player.OnStartOffenseTurn();
        }
        foreach (var player in Players[1 - currentOffenseSide])
        {
            player.RecoverStamina(1);
            player.OnStartDefenseTurn();
        }
    }
    private void OffenseTurnToDefenseTurn()
    {
        foreach (var player in Players[currentOffenseSide])
        {
            player.OnEndOffenseTurn();
        }

        // 防守方行动力上限 = 进攻方本回合消耗最多的行动力（规则书4.3），下限2点
        int maxSpent = 2;
        foreach (var player in Players[currentOffenseSide])
        {
            if (player.mobilitySpentThisTurn > maxSpent)
                maxSpent = player.mobilitySpentThisTurn;
        }

        foreach (var player in Players[1 - currentOffenseSide])
        {
            player.StartTurnMobility(maxSpent);
            player.ApplyOffBalancePenalty();
            player.OnStartDefenseTurn();
        }
    }
    private void ResolveTurn()
    {
        int resolvingOffenseSide = currentOffenseSide;
        int resolvingDefenseSide = 1 - currentOffenseSide;
        int offenseSideBefore = currentOffenseSide;
        bool possessionChanged = false;

        Player passingPlayer = GetPassingPlayer();
        if(passingPlayer != null)
        {
            Console.WriteLine($"{passingPlayer.name} is passing");
            passingPlayer.isPassing = true;
            var passResult = (passingPlayer.PendingPass ?? passingPlayer.Pass).Resolve();
            if (passResult.outOfBounds)
            {
                // 写意传球控球检定失败：球传出界，攻防转换（规则书5.1）
                Console.WriteLine("Ball out of bounds, possession changes");
                ChangePossession();
                possessionChanged = true;
            }
            else if (passResult.stolen && passResult.stealer != null)
            {
                Console.WriteLine($"{passResult.stealer.name} steals the pass, possession changes");
                GiveBallTo(passResult.stealer);
                possessionChanged = currentOffenseSide != offenseSideBefore;
            }
            else if (passResult.target != null)
            {
                Console.WriteLine($"{passingPlayer.name} passes to {passResult.target.name}");
                GiveBallTo(passResult.target);
                possessionChanged = currentOffenseSide != offenseSideBefore;
            }
        }

        // A pass consumes the ball action even if it changes possession.
        else if (GetShootingPlayer() is Player shootingPlayer)
        {
            int before = currentOffenseSide;
            ResolveShot(shootingPlayer);
            if (currentOffenseSide != before)
                possessionChanged = true;
        }

        foreach(var player in Players[resolvingDefenseSide])
        {
            player.OnEndDefenseTurn();
            player.RefreshAll();
        }

        foreach(var player in Players[resolvingOffenseSide])
        {
            player.RefreshAll();
        }

        if (!possessionChanged)
        {
            ShotClock--;
            Publish(new ShotClockChangedEvent(ShotClock));
            Console.WriteLine($"Shot clock: {ShotClock}s");
            if (ShotClock <= 0)
            {
                Console.WriteLine("Shot clock violation, possession changes");
                ChangePossession();
                possessionChanged = true;
            }
            else
            {
                // 正常回合推进：下一进攻回合 + Proceed末尾会把turnSide从防守方切到新进攻方
                StartOffenseTurn();
                currentTurnSide = 1 - currentOffenseSide;
            }
        }
        if (possessionChanged)
        {
            // 球权切换后，需要保证下一个Proceed链条中是"新的进攻方先行动"：
            //   Proceed 流程:
            //     if currentTurnSide == currentOffenseSide → OffenseTurnToDefenseTurn
            //     else → ResolveTurn
            //     currentTurnSide = 1 - currentTurnSide  ← 末尾无条件翻转
            //   新的进攻方 currentOffenseSide = N。如果我们想要下一次行动是进攻方回合
            //   (Proceed走OffenseTurnToDefenseTurn分支)，则翻转之前的currentTurnSide必须==N。
            //   但球权切换后用户接下来按P触发第一个Proceed，期望：
            //     → OffenseTurnToDefenseTurn (给新防守方分配行动力，保留新进攻方已分配的行动力)
            //     → 翻转 currentTurnSide = 1 - N = 防守方
            //     → 再按P：ResolveTurn → 再翻转 currentTurnSide = N = 进攻方 → 下一轮进攻方先动
            //   所以球权切换后Proceed之前，currentTurnSide应该设为 N = currentOffenseSide。
            //   【注意】ChangePossession/GiveBallTo本身也设置currentTurnSide，最终效果抵消Proceed尾部翻转保持一致。
            //   而这里我们正处在ResolveTurn内部，外面Proceed尾部还会再翻一次1-turnSide：
            //     若把currentTurnSide设成currentOffenseSide → 1-currentTurnSide=1-N=防守方
            //     → 下一个Proceed currentTurnSide=防守方 != currentOffenseSide=N → 直接走ResolveTurn分支
            //     → 再翻转1-turnSide=1-(防守方)=N=进攻方先动 → OK！
            //   不对！这意味着第一个Proceed直接走ResolveTurn(但进攻方回合都没开始)，防守方没行动力也没做动作，
            //   直接"ResolveTurn→进攻方回合开始"，但进攻方根本没释放技能=白跑一次推进。
            //   所以期望是：球权切换后第一个Proceed必须走OffenseTurnToDefenseTurn=先给防守方刷行动力
            //   然后Proceed尾部翻转到防守方。
            //   因此ResolveTurn内possessionChanged时，应该设置currentTurnSide=currentOffenseSide，
            //   让Proceed外面尾部翻转 1-currentTurnSide = 1-N = 防守方，
            //   这样下一个Proceed currentTurnSide=防守方≠N → 走ResolveTurn？又错了...
            //
            //   正确推导：球权切换后，新"回合序列"的执行顺序应该是：
            //     [进攻方回合] → [防守方回合] → Resolve → [下一轮进攻回合] → ...
            //   第一个用户按P（Proceed）应该走：OffenseTurnToDefenseTurn，
            //   = Proceed条件判断 currentTurnSide == currentOffenseSide → YES
            //   → 所以Proceed末尾翻转之前 currentTurnSide 必须=N。
            //   而Proceed末尾再翻1次 currentTurnSide = 1-N。
            //   用户再按P：currentTurnSide=1-N != N → 走ResolveTurn（=结算防守方回合+开启下一轮进攻回合）
            //   翻转后currentTurnSide=N → 再按P进入进攻方回合=正确。
            //
            //   现在ResolveTurn内部，外面Proceed会在返回后做currentTurnSide=1-currentTurnSide，
            //   因此如果想要在ResolveTurn返回后 currentTurnSide == N（=进攻方，让下次Proceed走Offense...），
            //   则ResolveTurn里必须设置 currentTurnSide = 1 - N = 1 - currentOffenseSide。
            currentTurnSide = 1 - currentOffenseSide;
        }
    }

    /// <summary>
    /// 即时结算抢断尝试（由StealSkill.Use在释放时立刻调用）。规则书5.5切球妙手：
    /// 防守方横移(Lateral) vs 进攻方控球(Handling)拼点。
    /// 大成功：GiveBallTo给抢断者，转换球权。
    /// 大失败：犯规，进攻方从设定球员位置阶段重新开始回合。
    /// 普通成功/普通失败：无影响。
    /// </summary>
    public void ResolveStealAttempt(Player defender, Player ballHandler)
    {
        int offenseSide = currentOffenseSide;
        int defenseSide = 1 - offenseSide;

        Console.WriteLine($"{defender.name} attempts to steal the ball from {ballHandler.name}");

        var contestResult = defender.MakeContest(ballHandler, EAbility.Lateral, EAbility.Handling);

        if (contestResult == ContestResult.CriticalSuccess)
        {
            // 抢断成功：转换球权
            Console.WriteLine($"{defender.name} successfully steals the ball!");
            GiveBallTo(defender);
            // 抢断是即时结算，不是在Proceed/ResolveTurn流程中调用的，
            // 调用完成后用户继续在控制台中操作技能，必须把currentTurnSide直接设为新进攻方，不要依赖Proceed翻转
            currentTurnSide = currentOffenseSide;
        }
        else if (contestResult == ContestResult.CriticalFailure)
        {
            // 大失败：犯规（规则书5.5），进攻方从设定球员位置阶段重新开始回合，进攻方从设定位置阶段重新开始回合
            Console.WriteLine($"{defender.name} fouled {ballHandler.name} on a steal attempt! Resetting offense setup.");

            // 虽然没有切球权（offenseSide 不变），但重新进入 SetupPositions 也应当清除旧的
            // SpeedUpMarker，避免新站位阶段球员身上仍显示旧方向/penalty marker。
            ClearAllSpeedUpMarkers();

            // 刷新所有防守方技能
            foreach (var player in Players[defenseSide])
            {
                player.OnEndDefenseTurn();
                player.RefreshAll();
            }
            // 刷新所有进攻方技能
            foreach (var player in Players[offenseSide])
            {
                player.RefreshAll();
            }
            // 重新站位 + 进攻回合重新开始
            SetupPositions();
            StartOffenseTurn();
            // currentTurnSide 保持或切回进攻方，保持从设定位置阶段继续
            currentTurnSide = offenseSide;
        }
        else
        {
            // 普通成功/普通失败：对双方均无影响（规则书5.5切球妙手）
            Console.WriteLine($"{defender.name} fails to steal, no effect.");
        }
    }

    /// <summary>
    /// 移动结算中的抢断（规则书4.3.2：干扰运球拼点大成功时抢断）。
    /// 由MoveSkill在盯防拼点大成功时调用。
    /// </summary>
    public void StealBallDuringMove(Player stealer, Player ballHandler)
    {
        Console.WriteLine($"{stealer.name} steals the ball from {ballHandler.name}!");
        GiveBallTo(stealer);
        // 抢断发生在移动过程中（非Proceed流程），直接把currentTurnSide设为新进攻方
        currentTurnSide = currentOffenseSide;
    }

    private Player GetPassingPlayer()
    {
        foreach(var player in Players[currentOffenseSide])
        {
            if(player.isPassing)
                return player;
        }
        return null;
    }

    private Player GetShootingPlayer()
    {
        foreach(var player in Players[currentOffenseSide])
        {
            if(player.isShooting)
                return player;
        }
        return null;
    }

    private void ResolveShot(Player shootingPlayer)
    {
        var result = shootingPlayer.Shoot.Resolve();
        int scoringSide = shootingPlayer.side;

        if (result.blocker != null || result.airball)
        {
            ChangePossession();
            return;
        }

        if (result.fouler != null)
        {
            Console.WriteLine($"{result.fouler.name} fouls {shootingPlayer.name}!");
            
            bool isThreePoint = IsBeyondThreePointLine(shootingPlayer);
            
            if (result.made)
            {
                int points = isThreePoint ? 3 : 2;
                AddScore(scoringSide, points, $"{shootingPlayer.name} {points}pt field goal (and-1)");
                Console.WriteLine("Shot made! And-1 free throw:");
                ResolveFreeThrows(shootingPlayer, 1);
                ChangePossession();
            }
            else
            {
                int freeThrowCount = isThreePoint ? 3 : 2;
                Console.WriteLine($"Shot missed. {freeThrowCount} free throws awarded:");
                bool lastMade = ResolveFreeThrows(shootingPlayer, freeThrowCount);
                if (!lastMade)
                {
                    ResolveRebound(shootingPlayer);
                }
                else
                {
                    ChangePossession();
                }
            }
            return;
        }

        if (result.made)
        {
            bool isThreePoint = IsBeyondThreePointLine(shootingPlayer);
            int points = isThreePoint ? 3 : 2;
            AddScore(scoringSide, points, $"{shootingPlayer.name} {points}pt field goal");
            ChangePossession();
        }
        else
        {
            ResolveRebound(shootingPlayer);
        }
    }

    private bool ResolveFreeThrows(Player shooter, int count)
    {
        const int freeThrowDifficulty = 10; // 规则书4.3.1：罚球固定难度（d20体系）
        bool lastMade = false;
        for (int i = 0; i < count; i++)
        {
            Console.Write($"Free throw {i + 1}/{count}: ");
            var roll = shooter.DiceValueD20(EAbility.Shooting);
            int value = roll.GetModifiedValue();
            lastMade = value >= freeThrowDifficulty;
            Console.WriteLine($"Roll: {value}, Difficulty: {freeThrowDifficulty} - {(lastMade ? "Made!" : "Missed.")}");
            if (lastMade)
                AddScore(shooter.side, 1, $"{shooter.name} free throw");
        }
        return lastMade;
    }

    /// <summary>从篮板后方（篮筐与底线之间）投篮的难度惩罚（规则书4.3.1）。d20体系下基础难度整体降低，惩罚相应提高以保持"几乎不可能命中"。</summary>
    public const int BehindBackboardShotPenalty = 20;

    internal int GetShotDifficulty(Player shootingPlayer, bool log = true)
    {
        Vector basketPosition = GetBasketPosition(currentOffenseSide);
        float distance = Vector.Distance(shootingPlayer.transform.position, basketPosition);
        // d20检定体系（规则书4.3.1）：3英尺内难度5，此后每英尺约+0.6，23英尺三分线处为17
        int difficulty = 5 + (int)MathF.Ceiling(MathF.Max(0, distance - 3f) * 0.6f);
        // 篮板后方：投篮者位于篮筐与底线之间（x 越过篮筐平面），视线被篮板遮挡
        bool behindBackboard = shootingPlayer.side == 0
            ? shootingPlayer.transform.x > basketPosition.x
            : shootingPlayer.transform.x < basketPosition.x;
        if (behindBackboard)
        {
            difficulty += BehindBackboardShotPenalty;
            if (log) Console.WriteLine($"Shot from behind the backboard: difficulty +{BehindBackboardShotPenalty}");
        }
        if (log) Console.WriteLine($"Shot distance: {distance:F1} ft, Shot difficulty: {difficulty}");
        return difficulty;
    }

    private void ChangePossession()
    {
        SetOffenseSide(1 - currentOffenseSide);
        Publish(new PossessionChangedEvent(currentOffenseSide));
        BeginOffense(allowFastBreak: true);
        Console.WriteLine($"Possession changes to Team {(currentOffenseSide == 0 ? 'A' : 'B')}");
    }

    private void SetOffenseSide(int newOffenseSide)
    {
        if (newOffenseSide == currentOffenseSide)
            return;

        int oldOffenseSide = currentOffenseSide;
        int oldDefenseSide = 1 - currentOffenseSide;

        // ============== 攻防转换：强制清除所有球队所有球员的 SpeedUpMarker ==============
        // 旧的 speedUpMarker(含penalty) 属于上一球权状态，如果带到新站位会造成：
        // ① 下一回合仍显示错误方向的加速箭头
        // ② speed modifier 残留影响新回合 speed 属性
        // ③ penalty marker 被判留在对方球队球员身上（抢断后归属队变化）
        // 所以在 OnEndOffense/OnEndDefense 之前先 force 清除，包括 isPenalty=true 的 marker。
        ClearAllSpeedUpMarkers();

        foreach (var player in Players[oldOffenseSide])
        {
            // Cancel only the outgoing possession's actions. RefreshAll would age timed buffs.
            if (player.isPassing)
                (player.PendingPass ?? player.Pass).Refresh();
            if (player.isShooting)
                player.Shoot.CancelPendingShot();
            player.OnEndOffense();
        }

        foreach (var player in Players[oldDefenseSide])
        {
            player.OnEndDefense();
        }

        currentOffenseSide = newOffenseSide;

        foreach (var player in Players[currentOffenseSide])
        {
            player.OnStartOffense();
        }

        foreach (var player in Players[1 - currentOffenseSide])
        {
            player.OnStartDefense();
        }

        // 强制更新所有球员朝向，避免旧半场angle残留
        float offenseAngle = currentOffenseSide == 0 ? 0f : MathF.PI;
        float defenseAngle = currentOffenseSide == 0 ? MathF.PI : 0f;
        foreach (var player in Players[currentOffenseSide])
        {
            if (player != null && player.transform != null)
                player.transform.angle = offenseAngle;
        }
        foreach (var player in Players[1 - currentOffenseSide])
        {
            if (player != null && player.transform != null)
                player.transform.angle = defenseAngle;
        }
    }

    /// <summary>
    /// 清除两队所有球员的 SpeedUpMarker。
    /// </summary>
    private void ClearAllSpeedUpMarkers()
    {
        for (int side = 0; side < 2; side++)
        {
            if (Players[side] == null) continue;
            foreach (var player in Players[side])
            {
                player?.ClearSpeedUpMarker();
            }
        }
    }

    private void ClearBall()
    {
        foreach (var player in Players.SelectMany(side => side))
        {
            player?.SetHasBall(false);
        }
    }

    private void GiveBallToDefaultOffensePlayer()
    {
        ClearBall();
        var player = Players[currentOffenseSide][0];
        if (player != null)
        {
            player.SetHasBall(true);
            player.OnCatch.Invoke();
        }
    }

    private void GiveBallTo(Player player)
    {
        int oldOffenseSide = currentOffenseSide;
        ClearBall();
        SetOffenseSide(player.side);

        // 抢断或防守篮板转换球权后，由玩家选择快攻或普通进攻。
        if (currentOffenseSide != oldOffenseSide)
        {
            BeginOffense(allowFastBreak: true, fastBreakBallHandler: player);
            return;
        }

        player.SetHasBall(true);
        player.OnCatch.Invoke();
    }

    private void ResolveRebound(Player shootingPlayer)
    {
        Vector basketPosition = GetBasketPosition(currentOffenseSide);
        List<Player> candidates = Players.SelectMany(side => side).Where(player => player != null).ToList();

        while (true)
        {
            int bestValue = int.MinValue;
            List<Player> winners = new();

            foreach (var player in candidates)
            {
                var roll = player.DiceValue(EAbility.Vertical, PhaseRebound);
                float distance = Vector.Distance(player.transform.position, basketPosition);
                int distancePenalty = -(int)MathF.Floor(distance / 3f);
                roll.AddModifier(new AttributeModifier<int>("Rebound distance modifier", distancePenalty));

                int blockingCount = CountPlayersBlockingRebound(player, basketPosition, candidates);
                if (blockingCount > 0)
                {
                    roll.AddModifier(new AttributeModifier<int>("Players blocking rebound", -blockingCount));
                }

                int value = roll.GetModifiedValue();

                Console.WriteLine($"{player.name} rebound value: {value} (distance: {distance:F1}, distance penalty: {distancePenalty}, blocked by: {blockingCount})");

                if (value > bestValue)
                {
                    bestValue = value;
                    winners.Clear();
                    winners.Add(player);
                }
                else if (value == bestValue)
                {
                    winners.Add(player);
                }
            }

            if (winners.Count == 1)
            {
                Player winner = winners[0];
                GiveBallTo(winner);
                Console.WriteLine($"{winner.name} gets the rebound, Team {(currentOffenseSide == 0 ? 'A' : 'B')} gains possession");
                return;
            }

            Console.WriteLine("Rebound contest tied, tied players contest again");
            candidates = winners;
        }
    }

    private int CountPlayersBlockingRebound(Player rebounder, Vector basketPosition, List<Player> allPlayers)
    {
        int count = 0;
        Vector reboundDirection = basketPosition - rebounder.transform.position;
        float reboundDistance = reboundDirection.Magnitude;

        if (reboundDistance < 0.01f) return 0;

        foreach (var other in allPlayers)
        {
            if (other == rebounder) continue;

            Vector toOther = other.transform.position - rebounder.transform.position;
            float projectionLength = Vector.Dot(toOther, reboundDirection) / reboundDistance;

            if (projectionLength > 0 && projectionLength < reboundDistance)
            {
                float distanceToLine = (toOther - reboundDirection * (projectionLength / reboundDistance)).Magnitude;
                if (distanceToLine < 3f)
                {
                    count++;
                }
            }
        }

        return count;
    }
    public void Proceed(){
        if (turnEngine.GetCurrentStep(state) == TurnStep.OffenseAction) {
            OffenseTurnToDefenseTurn();
        }
        else{
            ResolveTurn();
        }
        turnEngine.CompleteStep(state);
    }
    #endregion

    #region Utility

    public const float ThreePointDistance = 23f;

    /// <summary>篮板拼点阶段的message标识（供篮板类被动buff区分检定场景）。</summary>
    public const string PhaseRebound = "Rebound";

    /// <summary>抢位/卡位对抗拼点阶段的message标识（供卡位类被动buff区分检定场景）。</summary>
    public const string PhasePositionContest = "PositionContest";

    public Vector GetBasketPosition(int offenseSide)
    {
        float x = offenseSide == 0 ? 46f - 5.25f : -46f + 5.25f;
        return new Vector(x, 0);
    }

    public bool IsBeyondThreePointLine(Player player)
    {
        if (player?.transform == null) return false;
        Vector basketPosition = GetBasketPosition(player.side);
        float distance = Vector.Distance(player.transform.position, basketPosition);
        return distance > ThreePointDistance;
    }

    /// <summary>球队得分，同时打印当前比分。side: 0=TeamA 1=TeamB</summary>
    public void AddScore(int side, int points, string reason)
    {
        if (side < 0 || side > 1) return;
        Score[side] += points;
        Publish(new ScoreChangedEvent(side, points, Score[0], Score[1]));
        Console.WriteLine($"+{points} {reason} to Team {(side == 0 ? 'A' : 'B')}. Current Score: {GetScoreText()}");
    }

    public string GetScoreText() => $"Team A {Score[0]} : Team B {Score[1]}";

    public void PrintCurrentScore() => Console.WriteLine($"Score: {GetScoreText()}");

    #endregion
}
