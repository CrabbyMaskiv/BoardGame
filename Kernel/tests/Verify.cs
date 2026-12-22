using System;
using BoardGame.Buffs;

namespace BoardGame;

/// <summary>
/// 内核回归验证：骰子、属性、技能、Buff、回合及状态快照。
/// 运行：dotnet run --project tests/BoardGame.Tests.csproj。
/// </summary>
public static class Verify
{
    public static int Run()
    {
        int failures = 0;

        void Check(string name, object actual, object expected)
        {
            bool pass = actual.Equals(expected);
            Console.WriteLine($"[{(pass ? "PASS" : "FAIL")}] {name}: 实际={actual} 预期={expected}");
            if (!pass) failures++;
        }

        // 混合掷骰使用同一随机流；重新设置种子应从序列起点重放。
        var dice = DiceManager.Instance;
        try
        {
            foreach (int seed in new[] { 0, 12345, -17 })
            {
                var expectedRandom = new Random(seed);
                var firstRun = new int[60];
                dice.SetSeed(seed);
                bool matches = true;
                for (int i = 0; i < firstRun.Length; i += 3)
                {
                    firstRun[i] = dice.Roll(3);
                    firstRun[i + 1] = dice.Roll1D20();
                    firstRun[i + 2] = dice.Roll2D6();
                    matches &= firstRun[i] == expectedRandom.Next(1, 4);
                    matches &= firstRun[i + 1] == expectedRandom.Next(1, 21);
                    matches &= firstRun[i + 2] == expectedRandom.Next(1, 7) + expectedRandom.Next(1, 7);
                }
                Check($"种子{seed}: 所有掷骰共用随机流", matches, true);
                dice.SetSeed(seed);
                bool replays = true;
                for (int i = 0; i < firstRun.Length; i += 3)
                {
                    replays &= dice.Roll(3) == firstRun[i];
                    replays &= dice.Roll1D20() == firstRun[i + 1];
                    replays &= dice.Roll2D6() == firstRun[i + 2];
                }
                Check($"种子{seed}: 重设后重放混合掷骰", replays, true);
            }
        }
        finally
        {
            dice.SetSeed(null);
        }

        // 1. 基础属性 + 普通修饰器：带不带 message 行为一致
        var attr = new Attribute<int>(10);
        attr.AddModifier(new AttributeModifier<int>("plain", 3));
        Check("普通修饰器忽略message", attr.GetModifiedValue("AnyPhase"), 13);
        Check("普通修饰器无参一致", attr.GetModifiedValue(), 13);

        // 2. 上下文修饰器：按 message 返回注册值，未注册返回默认值 0
        var contested = new ContextualAttributeModifier<int>("contested", 0);
        contested.SetContextValue(ShootSkill.PhaseBlockContest, +2);
        contested.SetContextValue(ShootSkill.PhaseShotRoll, -2);

        var shooting = new Attribute<int>(8);
        shooting.AddModifier(contested);
        Check("拼点阶段 +2 生效", shooting.GetModifiedValue(ShootSkill.PhaseBlockContest), 10);
        Check("命中阶段 -2 生效", shooting.GetModifiedValue(ShootSkill.PhaseShotRoll), 6);
        Check("无关阶段不生效(默认0)", shooting.GetModifiedValue("OtherPhase"), 8);
        Check("null message 不生效", shooting.GetModifiedValue(null), 8);

        // 3. 混合场景：FindRhythm(+1仅命中阶段) 与 contested 共存，互不影响
        var rhythm = new ContextualAttributeModifier<int>("rhythm", 0);
        rhythm.SetContextValue(ShootSkill.PhaseShotRoll, +1);
        shooting.AddModifier(rhythm);
        Check("拼点阶段只有contested生效", shooting.GetModifiedValue(ShootSkill.PhaseBlockContest), 10);
        Check("命中阶段 contested-2 与 rhythm+1 叠加", shooting.GetModifiedValue(ShootSkill.PhaseShotRoll), 7);

        // 5. Remove 后不再生效
        shooting.RemoveModifier(contested);
        shooting.RemoveModifier(rhythm);
        Check("Remove后恢复基础值", shooting.GetModifiedValue(ShootSkill.PhaseShotRoll), 8);

        var rhythmPlayer = new Player("Rhythm", 2, 0, 0, 0, 0, 0, 50);
        var rhythmSkill = new FindRhythmSkill(rhythmPlayer);
        rhythmPlayer.AddCustomSkill("BoardGame.FindRhythmSkill", rhythmSkill);
        rhythmPlayer.shooting.AddModifier(rhythm); // An unrelated bonus for the same shot phase.
        for (int turn = 1; turn <= 3; turn++)
        {
            rhythmPlayer.StartTurnMobility(5);
            rhythmSkill.Use();
            rhythmSkill.Use();
            Check("Two rhythm uses cost four AP", rhythmPlayer.mobility, 1);
            Check("Two rhythm uses cost two stamina", rhythmPlayer.stamina, 50 - 2 * turn);
            Check("Third use requires more AP", rhythmSkill.Feasible(), false);
            rhythmSkill.Use();
            Check("Both bonuses stack for this shot roll",
                rhythmPlayer.shooting.GetModifiedValue(ShootSkill.PhaseShotRoll), 5);
            Check("Rhythm does not affect a block contest",
                rhythmPlayer.shooting.GetModifiedValue(ShootSkill.PhaseBlockContest), 2);
            rhythmPlayer.RefreshAll();
            Check("No rhythm stacks survive the turn",
                rhythmPlayer.shooting.GetModifiedValue(ShootSkill.PhaseShotRoll), 3);
            Check("Refresh preserves the unrelated modifier only", rhythmPlayer.shooting.GetModifiers().Count, 1);
            rhythmSkill.Refresh();
            Check("Repeated refresh leaves other bonuses intact", rhythmPlayer.shooting.GetModifiers()[0], rhythm);
        }

        // 6. Stephen Curry 角色卡：属性、被动buff、自定义技能加载
        const string curryJson = @"{
            ""Name"": ""Stephen Curry"", ""Shooting"": 5, ""Vertical"": 0, ""Lateral"": 2,
            ""Physicality"": 1, ""Handling"": 4, ""Speed"": 3, ""StaminaMax"": 50,
            ""ProficiencyBonus"": {},
            ""Skills"": [""BoardGame.GravitySkill"", ""BoardGame.SmallBigSkill"",
                          ""BoardGame.AnkleBreakerSkill"", ""BoardGame.CreativePassSkill"", ""BoardGame.PocketPassSkill""],
            ""Buffs"": [""BoardGame.Buffs.ReduceShootCostBuff"", ""BoardGame.Buffs.ThreePointMasterBuff""]
        }";
        var curry = PlayerConfig.LoadFromJson(curryJson);
        Check("Curry投篮属性", curry.shooting.Value, 5);
        Check("Curry速度属性", curry.speed.Value, 3);
        Check("快速出手: 投篮消耗-1 (2→1)", curry.Shoot.MobilityCost.GetModifiedValue(), 1f);
        bool hasThreePointMaster = false;
        foreach (var m in curry.shooting.GetModifiers())
            if (m.info == "Three-point bonus +2") hasThreePointMaster = true;
        Check("三分大师+2修饰器已挂载", hasThreePointMaster, true);
        Check("自定义技能数量(5主动)", curry.CustomSkills.Count, 5);
        Check("Buffs集中管理数量(2被动)", curry.Buffs.Count, 2);

        // 7. 限时buff生命周期：AddBuff(buff,1) 在RefreshAll一次后移除
        var receiver = new Player("Receiver", 0, 0, 0, 0, 0, 0, 50);
        var catchBonus = new CatchAndShootBuff();
        receiver.AddBuff(catchBonus);
        Check("Catch bonus starts inactive", catchBonus.ActiveCount, 0);
        receiver.OnCatch.Invoke();
        Check("Catch activates discount", catchBonus.ActiveCount, 1);
        receiver.OnStartDribble.Invoke();
        Check("Dribbling removes discount", catchBonus.ActiveCount, 0);
        receiver.RemoveBuff(catchBonus);
        var timedBuff = new BoardGame.Buffs.PocketPassCatchBuff();
        receiver.AddBuff(timedBuff, 1);
        Check("限时buff已生效(+1投篮)", receiver.shooting.GetModifiedValue(), 1);
        receiver.RefreshAll();
        Check("1回合后限时buff已移除", receiver.shooting.GetModifiedValue(), 0);
        Check("Buffs列表已清空", receiver.Buffs.Count, 0);

        // 8. 勇士队角色卡加载（Config文件）
        bool HasMod(Attribute<int> attr, string info)
        {
            foreach (var m in attr.GetModifiers())
                if (m.info.Contains(info)) return true;
            return false;
        }

        var klay = PlayerConfig.LoadFromFile("Config/klay_thompson.json");
        Check("Klay技能数", klay.CustomSkills.Count, 3);
        Check("Klay buff数", klay.Buffs.Count, 2);
        Check("Klay三分精英+1挂载", HasMod(klay.shooting, "Three-point bonus +1"), true);

        var debugPlayer = PlayerConfig.LoadFromFile("Config/player_debug.json");
        Check("配置中的行动力上限已加载", debugPlayer.maxMobility, 7);

        var draymond = PlayerConfig.LoadFromFile("Config/draymond_green.json");
        Check("Draymond技能数", draymond.CustomSkills.Count, 3);
        Check("Draymond buff数", draymond.Buffs.Count, 3);
        Check("封盖大师挂载(摸高+2)", HasMod(draymond.vertical, "Block master"), true);
        Check("防守智商: 换对位0消耗(1-1)", draymond.Matchup.MobilityCost.GetModifiedValue(), 0f);

        var iguodala = PlayerConfig.LoadFromFile("Config/andre_iguodala.json");
        Check("Iguodala技能数", iguodala.CustomSkills.Count, 3);
        Check("Iguodala buff数", iguodala.Buffs.Count, 3);

        var durant = PlayerConfig.LoadFromFile("Config/kevin_durant.json");
        Check("Durant技能数", durant.CustomSkills.Count, 2);
        Check("Durant buff数", durant.Buffs.Count, 3);
        Check("高出手点挂载(摸高上下文+2)", HasMod(durant.vertical, "High release"), true);
        Check("中距离大师挂载(投篮+2)", HasMod(durant.shooting, "Mid-range master"), true);

        // 9. LeBron James：背身模式行为
        var lebron = PlayerConfig.LoadFromFile("Config/lebron_james.json");
        Check("LeBron技能数", lebron.CustomSkills.Count, 7);
        Check("LeBron buff数", lebron.Buffs.Count, 3);
        Check("终结大师挂载(投篮+2)", HasMod(lebron.shooting, "Finisher"), true);
        lebron.SetHasBall(true);
        lebron.GetCustomSkill("BoardGame.PostUpModeSkill").Use();
        Check("背身模式: 控球+2", lebron.handling.GetModifiedValue(), 6);
        lebron.SetSpeedUpMarker(0f);
        Check("背身模式: 无法获得加速标记", lebron.speedUpMarker == null, true);
        lebron.OnPassResolved.Invoke();
        Check("传球后背身模式自动取消", lebron.Buffs.Count, 3);
        lebron.SetSpeedUpMarker(0f);
        Check("取消后恢复获得加速标记", lebron.speedUpMarker != null, true);

        // 10. 骑士队其余四人
        var kyrie = PlayerConfig.LoadFromFile("Config/kyrie_irving.json");
        Check("Kyrie技能数", kyrie.CustomSkills.Count, 4);
        Check("Kyrie buff数", kyrie.Buffs.Count, 1);
        Check("Kyrie属性", kyrie.shooting.Value * 10 + kyrie.handling.Value, 55);

        var love = PlayerConfig.LoadFromFile("Config/kevin_love.json");
        Check("Love技能数", love.CustomSkills.Count, 8);
        Check("Love buff数", love.Buffs.Count, 3);
        Check("Love背身模式技能已加载", love.GetCustomSkill("BoardGame.PostUpModeSkill") != null, true);

        var jr = PlayerConfig.LoadFromFile("Config/jr_smith.json");
        Check("JR技能数", jr.CustomSkills.Count, 3);
        Check("JR buff数", jr.Buffs.Count, 2);

        // 抽风手感：命中3次叠到+3，打铁清零
        jr.OnShotResolved.Invoke(true);
        jr.OnShotResolved.Invoke(true);
        jr.OnShotResolved.Invoke(true);
        jr.OnShotResolved.Invoke(true); // 第4次命中，封顶+3
        Check("抽风手感叠满(命中x4→+3)", jr.shooting.GetModifiedValue(ShootSkill.PhaseShotRoll), 7); // 基础4+3
        jr.OnShotResolved.Invoke(false);
        Check("打铁后层数清零", jr.shooting.GetModifiedValue(ShootSkill.PhaseShotRoll), 4); // 回到基础4

        var tt = PlayerConfig.LoadFromFile("Config/tristan_thompson.json");
        Check("TT技能数", tt.CustomSkills.Count, 2);
        Check("TT buff数", tt.Buffs.Count, 4);

        // 12. 基础防守重心和切换对位
        var offensePlayer = new Player("Offense", 0, 0, 0, 0, 0, 0, 50);
        var defender = new Player("Defender", 0, 0, 0, 0, 0, 0, 50);
        offensePlayer.SetSide(0);
        defender.SetSide(1);
        var mm = MatchManager.Instance;
        mm.SetPlayerCounts(1, 1);
        mm.Players[0][0] = offensePlayer;
        mm.Players[1][0] = defender;
        mm.currentOffenseSide = 0;
        defender.OnStartDefense();
        Check("默认防守重心为盯防", defender.defendCollider.IsEnabled(), true);
        defender.SetDefenseFocus(EDefenseFocus.BoxOut, true);
        Check("卡位重心启用卡位碰撞体", defender.boxOutCollider.IsEnabled(), true);
        Check("卡位与盯防可同时启用", defender.defendCollider.IsEnabled(), true);
        Check("双重防守重心计数", defender.GetActiveDefenseFocusCount(), 2);
        defender.SetDefenseFocus(EDefenseFocus.Mark, false);
        Check("独立关闭盯防重心", defender.defendCollider.IsEnabled(), false);
        defender.StartTurnMobility(5);
        defender.Matchup.Use(offensePlayer);
        Check("防守回合可切换对位", defender.matchup == offensePlayer, true);
        Check("切换对位消耗行动力", defender.mobility, 4);
        defender.Matchup.Use(offensePlayer);
        Check("重复指定当前对位不消耗行动力", defender.mobility, 4);
        Check("没有其他对手时不可换防", defender.Matchup.Feasible(), false);

        // 11. 篮板后方投篮难度惩罚（规则书4.3.1）：篮筐在 ±40.75ft 处，板后 +15
        var behindShooter = new Player("Behind", 3, 0, 0, 0, 0, 0, 50);
        behindShooter.SetSide(0);
        behindShooter.transform = new Transform(44f, 0f, 0f);
        mm.currentOffenseSide = 0;
        Check("篮板后方投篮难度(6+20=26)", mm.GetShotDifficulty(behindShooter), 26);

        var frontShooter = new Player("Front", 3, 0, 0, 0, 0, 0, 50);
        frontShooter.SetSide(0);
        frontShooter.transform = new Transform(40f, 0f, 0f);
        Check("篮筐正前方投篮难度(0.75ft→5)", mm.GetShotDifficulty(frontShooter), 5);

        var behindShooterB = new Player("BehindB", 3, 0, 0, 0, 0, 0, 50);
        behindShooterB.SetSide(1);
        behindShooterB.transform = new Transform(-44f, 0f, 0f);
        mm.currentOffenseSide = 1;
        Check("B侧篮板后方投篮难度(26)", mm.GetShotDifficulty(behindShooterB), 26);
        mm.currentOffenseSide = 0;

        var midRangeShooter = new Player("Mid", 3, 0, 0, 0, 0, 0, 50);
        midRangeShooter.SetSide(0);
        midRangeShooter.transform = new Transform(40.75f - 15f, 0f, 0f);
        Check("15英尺投篮难度(13)", mm.GetShotDifficulty(midRangeShooter), 13);

        var threeShooter = new Player("Three", 3, 0, 0, 0, 0, 0, 50);
        threeShooter.SetSide(0);
        threeShooter.transform = new Transform(40.75f - 23f, 0f, 0f);
        Check("三分线投篮难度(17)", mm.GetShotDifficulty(threeShooter), 17);

        Check("Equal vertical contest rerolls ties", ShotEstimate.BlockChance(0), 0.5);
        Check("Unreachable block", ShotEstimate.BlockChance(-10), 0.0);
        Check("Unavoidable block", ShotEstimate.BlockChance(10), 1.0);
        Check("Three point boundary", ShotEstimate.Calculate(threeShooter).PointValue, 2);
        Check("Behind board", ShotEstimate.Calculate(behindShooter).FieldGoalProbability, 0.0);
        var marker = new Player("Marker", 0, 0, 0, 0, 0, 0, 50);
        marker.SetSide(1);
        marker.transform = new Transform(26f, 0f, 0f);
        marker.matchup = midRangeShooter;
        mm.Players[1][0] = marker;
        dice.SetSeed(177);
        Check("Passive contest penalty", ShotEstimate.Calculate(midRangeShooter).FieldGoalProbability, 0.5);
        marker.SetBlocking(true);
        Check("Active contest", ShotEstimate.Calculate(midRangeShooter).ExpectedPoints, 0.5);
        midRangeShooter.shooting.AddModifier(rhythm);
        Check("Shot roll modifier", ShotEstimate.Calculate(midRangeShooter).FieldGoalProbability, 0.275);
        Check("Estimator preserves dice", dice.Roll1D20(), new Random(177).Next(1, 21));
        Check("Estimator preserves modifiers", midRangeShooter.shooting.GetModifiers().Count, 1);
        dice.SetSeed(null);
        mm.Players[1][0] = defender;

        // 13. 核心状态与回合引擎不依赖 MatchManager 单例或终端
        var turnState = new GameState
        {
            CurrentOffenseSide = 1,
            CurrentTurnSide = 1,
            ShotClock = MatchManager.NormalOffenseShotClock
        };
        var turnEngine = new TurnEngine();
        Check("回合引擎识别进攻行动阶段", turnEngine.GetCurrentStep(turnState), TurnStep.OffenseAction);
        turnEngine.CompleteStep(turnState);
        Check("回合引擎独立切换行动方", turnState.CurrentTurnSide, 0);
        Check("回合引擎识别防守结算阶段", turnEngine.GetCurrentStep(turnState), TurnStep.ResolveDefenseAction);
        Check("比赛状态保留独立计时器", turnState.ShotClock, MatchManager.NormalOffenseShotClock);

        // 14. JSON 快照保留身份、精度、待结算目标及当前 Buff。
        mm.SetPlayerCounts(3, 1);
        var passer = new Player("同名\"球员", 1, 2, 3, 4, 5, 6, 50);
        var catcher = new Player("同名\"球员", 1, 2, 3, 4, 5, 6, 50);
        passer.SetSide(0);
        catcher.SetSide(0);
        mm.Players[0][0] = passer;
        mm.Players[0][1] = catcher;
        mm.Players[1][0] = defender;
        mm.currentOffenseSide = 0;
        mm.currentTurnSide = 0;
        defender.matchup = catcher;
        defender.transform = new Transform(10f, 0f, 0f);
        catcher.transform = new Transform(5f, 0f, 0f);
        passer.transform = new Transform(1.234567f, -2.345678f, 0.1234567f);
        passer.SetHasBall(true);
        passer.Pass.Use(1);
        var snapshotBuff = new PocketPassCatchBuff();
        catcher.AddBuff(snapshotBuff, 1);
        var oldCulture = System.Globalization.CultureInfo.CurrentCulture;
        string snapshotJson;
        try
        {
            System.Globalization.CultureInfo.CurrentCulture = new System.Globalization.CultureInfo("fr-FR");
            snapshotJson = SnapshotWriter.SerializeState(mm);
        }
        finally
        {
            System.Globalization.CultureInfo.CurrentCulture = oldCulture;
        }
        using (var document = System.Text.Json.JsonDocument.Parse(snapshotJson))
        {
            var teams = document.RootElement.GetProperty("teams");
            var passState = teams[0].GetProperty("players")[0];
            var catchState = teams[0].GetProperty("players")[1];
            var defenseState = teams[1].GetProperty("players")[0];
            Check("JSON姓名转义往返", passState.GetProperty("name").GetString()!, passer.name);
            Check("JSON位置无显示精度截断", passState.GetProperty("position").GetProperty("x").GetSingle(), passer.transform.x);
            Check("传球目标队伍", passState.GetProperty("pass_target").GetProperty("side").GetInt32(), 0);
            Check("传球目标编号", passState.GetProperty("pass_target").GetProperty("index").GetInt32(), 1);
            Check("对位目标编号", defenseState.GetProperty("matchup_target").GetProperty("index").GetInt32(), 1);
            Check("无对位目标为null", passState.GetProperty("matchup_target").ValueKind, System.Text.Json.JsonValueKind.Null);
            Check("空球员槽位保留", teams[0].GetProperty("players")[2].ValueKind, System.Text.Json.JsonValueKind.Null);
            Check("导出当前限时Buff", catchState.GetProperty("buffs")[0].GetProperty("type").GetString()!, typeof(PocketPassCatchBuff).FullName!);
            Check("无Buff为空数组", passState.GetProperty("buffs").GetArrayLength(), 0);
        }
        passer.SetPassing(false); // 留有旧 Pass.target 时也不能导出为待结算目标。
        catcher.RemoveBuff(snapshotBuff);
        using (var document = System.Text.Json.JsonDocument.Parse(SnapshotWriter.SerializeState(mm)))
        {
            var players = document.RootElement.GetProperty("teams")[0].GetProperty("players");
            Check("已结束传球不导出旧目标", players[0].GetProperty("pass_target").ValueKind, System.Text.Json.JsonValueKind.Null);
            Check("已移除Buff不再导出", players[1].GetProperty("buffs").GetArrayLength(), 0);
        }

        // 15. Buff 层数和持续时间随实际生命周期更新。
        var streakBuff = new StreakShooterBuff(catcher);
        catcher.AddBuff(streakBuff);
        catcher.AddBuff(snapshotBuff, 2);
        System.Text.Json.JsonElement ExportCatchBuff(int index)
        {
            using var document = System.Text.Json.JsonDocument.Parse(SnapshotWriter.SerializeState(mm));
            return document.RootElement.GetProperty("teams")[0].GetProperty("players")[1]
                .GetProperty("buffs")[index].Clone();
        }
        Check("可叠层Buff初始层数为0", ExportCatchBuff(0).GetProperty("stacks").GetInt32(), 0);
        Check("永久Buff无计时器", ExportCatchBuff(0).GetProperty("turns_left").ValueKind, System.Text.Json.JsonValueKind.Null);
        Check("非叠层Buff层数为null", ExportCatchBuff(1).GetProperty("stacks").ValueKind, System.Text.Json.JsonValueKind.Null);
        Check("限时Buff初始剩余2次刷新", ExportCatchBuff(1).GetProperty("turns_left").GetInt32(), 2);
        for (int shot = 0; shot < 4; shot++) catcher.OnShotResolved.Invoke(true);
        Check("导出叠层上限3", ExportCatchBuff(0).GetProperty("stacks").GetInt32(), 3);
        catcher.OnShotResolved.Invoke(false);
        Check("投篮失败后导出0层", ExportCatchBuff(0).GetProperty("stacks").GetInt32(), 0);
        catcher.RefreshAll();
        Check("刷新后剩余1次", ExportCatchBuff(1).GetProperty("turns_left").GetInt32(), 1);
        catcher.RefreshAll();
        Check("到期限时Buff移除，永久Buff保留", catcher.Buffs.Count, 1);
        Check("到期Buff不再提供投篮加成", catcher.shooting.GetModifiedValue(), 1);

        // 16. 失衡的实际扣减计入消耗，并传递到防守阶段。
        passer.StartTurnMobility(5);
        passer.AddOffBalance(3);
        passer.ApplyOffBalancePenalty();
        Check("失衡后剩余行动力", passer.mobility, 2);
        Check("失衡计入本回合消耗", passer.mobilitySpentThisTurn, 3);
        Check("失衡结算后清除", passer.offBalanceCount, 0);
        passer.ApplyOffBalancePenalty();
        Check("重复结算不重复消耗", passer.mobilitySpentThisTurn, 3);
        passer.SpendMobility(1);
        Check("失衡与普通行动消耗累加", passer.mobilitySpentThisTurn, 4);
        mm.SetPlayerCounts(1, 1);
        mm.Players[0][0] = passer;
        mm.Players[1][0] = defender;
        mm.currentOffenseSide = 0;
        mm.currentTurnSide = 0;
        mm.Proceed();
        Check("防守阶段行动力包含进攻方失衡消耗", defender.maxMobility, 4);
        passer.StartTurnMobility(5);
        passer.AddOffBalance(8);
        passer.ApplyOffBalancePenalty();
        Check("失衡过量扣至零", passer.mobility, 0);
        Check("过量失衡仅统计实际扣减", passer.mobilitySpentThisTurn, 5);
        passer.StartTurnMobility(5);
        Check("新回合清空消耗", passer.mobilitySpentThisTurn, 0);

        // 17. 实际写出的三份 JSON 共享编号，参数结构和等待方约束正确。
        mm.SetPlayerCounts(3, 1);
        mm.Players[0][0] = passer;
        mm.Players[0][1] = catcher;
        mm.Players[1][0] = defender;
        passer.SetHasBall(true);
        passer.Pass.Use(1);
        catcher.AddBuff(snapshotBuff, 2);
        catcher.AddCustomSkill("BoardGame.CrashBoardsSkill", new CrashBoardsSkill(catcher));
        var originalDirectory = System.IO.Directory.GetCurrentDirectory();
        try
        {
            foreach (int side in new[] { 0, 1 })
            {
                mm.currentTurnSide = side;
                string directory = System.IO.Path.Combine(originalDirectory, "artifacts", "tests", "snapshots", side == 0 ? "side_a" : "side_b");
                System.IO.Directory.CreateDirectory(directory);
                System.IO.Directory.SetCurrentDirectory(directory);
                SnapshotWriter.WriteAll(mm);
                using var stateDoc = System.Text.Json.JsonDocument.Parse(System.IO.File.ReadAllText(SnapshotWriter.GameStateFile));
                using var activeDoc = System.Text.Json.JsonDocument.Parse(System.IO.File.ReadAllText(side == 0 ? SnapshotWriter.FeasibleSkillsFileA : SnapshotWriter.FeasibleSkillsFileB));
                using var waitingDoc = System.Text.Json.JsonDocument.Parse(System.IO.File.ReadAllText(side == 0 ? SnapshotWriter.FeasibleSkillsFileB : SnapshotWriter.FeasibleSkillsFileA));
                Check("JSON schema版本", stateDoc.RootElement.GetProperty("schema_version").GetInt32(), 2);
                Check("状态与技能快照编号一致", activeDoc.RootElement.GetProperty("snapshot_id").GetString()!, stateDoc.RootElement.GetProperty("snapshot_id").GetString()!);
                Check("等待方快照编号一致", waitingDoc.RootElement.GetProperty("snapshot_id").GetString()!, stateDoc.RootElement.GetProperty("snapshot_id").GetString()!);
                Check("等待方无可执行动作", waitingDoc.RootElement.GetProperty("actions").GetArrayLength(), 0);
                bool hasProceed = false, hasMove = false, hasFocus = false;
                foreach (var action in activeDoc.RootElement.GetProperty("actions").EnumerateArray())
                {
                    string actionId = action.GetProperty("action_id").GetString()!;
                    hasProceed |= actionId == "proceed";
                    hasFocus |= actionId == "focus";
                    if (actionId == "move")
                    {
                        hasMove = true;
                        var parameters = action.GetProperty("parameters");
                        Check("移动参数为数值区间", parameters[0].GetProperty("kind").GetString()!, "continuous");
                        Check("距离下界为开区间", parameters[0].GetProperty("min_inclusive").GetBoolean(), false);
                        Check("曲率负下界", parameters[1].GetProperty("min").GetDouble(), -0.1);
                    }
                }
                Check("可行清单含proceed", hasProceed, true);
                Check("可行清单含移动", hasMove, true);
                Check("基础重心仅在防守阶段提供", hasFocus, side == 1);
            }
        }
        finally
        {
            System.IO.Directory.SetCurrentDirectory(originalDirectory);
        }

        // 18. 封盖仅限防守方，距离惩罚分段递增。
        mm.currentOffenseSide = 0;
        var offenseBlocker = new Player("Offense blocker", 0, 0, 0, 0, 0, 0, 10);
        offenseBlocker.SetSide(0);
        var defenseBlocker = new Player("Defense blocker", 0, 0, 0, 0, 0, 0, 10);
        defenseBlocker.SetSide(1);
        Check("进攻方不能封盖", offenseBlocker.Block.Feasible(), false);
        Check("Block requires a matchup", defenseBlocker.Block.Feasible(), false);
        defenseBlocker.matchup = offenseBlocker;
        offenseBlocker.transform = new Transform(0, 0, 0);
        defenseBlocker.transform = new Transform(8, 0, 0);
        mm.SetPlayerCounts(1, 1);
        mm.Players[0][0] = offenseBlocker;
        mm.Players[1][0] = defenseBlocker;
        Check("Block allowed at eight feet", defenseBlocker.Block.Feasible(), true);
        defenseBlocker.Block.Use();
        Check("In-range block affects estimate", ShotEstimate.Calculate(offenseBlocker).BlockProbability > 0, true);
        defenseBlocker.transform = new Transform(8.01f, 0, 0);
        Check("Moved out of range before resolution", defenseBlocker.CanContestBlock(offenseBlocker), false);
        Check("Distant block excluded from estimate", ShotEstimate.Calculate(offenseBlocker).BlockProbability, 0.0);
        defenseBlocker.Block.Refresh();
        Check("Cannot declare a distant block", defenseBlocker.Block.Feasible(), false);
        Check("3英尺内封盖无距离惩罚", BlockSkill.GetDistancePenalty(3f), 0);
        Check("6英尺封盖距离惩罚-1", BlockSkill.GetDistancePenalty(6f), -1);
        Check("9英尺封盖距离惩罚-2", BlockSkill.GetDistancePenalty(9f), -2);

        mm.SetPlayerCounts(2, 1);
        mm.Players[0][0] = offenseBlocker;
        mm.Players[0][1] = catcher;
        mm.Players[1][0] = defenseBlocker;
        offenseBlocker.isShooting = true;
        var crash = catcher.CustomSkills["BoardGame.CrashBoardsSkill"];
        int initialStamina = catcher.stamina;
        crash.Use(6);
        Check("Invalid crash preserves use", crash.Feasible(), true);
        crash.Use(1, 0);
        Check("Crash unavailable after use", crash.Feasible(), false);
        crash.Use(1, 0);
        Check("Repeated crash costs nothing", catcher.stamina, initialStamina - 1);
        catcher.RefreshAll();
        Check("Crash refreshed next turn", crash.Feasible(), true);

        mm.SetInteraction(new TrainingBridge.TrainingInteraction("normal", new TrainingBridge.FixedSetupPolicy()));
        mm.SetPlayerCounts(1, 1);
        // The airball starts a fresh shot clock for the live rebound case.
        foreach (int deficit in new[] { 14, 13 })
        {
            mm.currentOffenseSide = mm.currentTurnSide = 0;
            // A guaranteed offensive rebound distinguishes a live miss from a turnover.
            var shooter = new Player("Shooter", 0, 50, 0, 0, 0, 0, 50);
            shooter.SetSide(0);
            shooter.transform = new Transform(0, 0, 0);
            shooter.SetHasBall(true);
            mm.Players[0][0] = shooter;
            mm.Players[1][0] = defenseBlocker;
            defenseBlocker.transform = new Transform(10, 0, 0);
            defenseBlocker.SetHasBall(false);
            defenseBlocker.matchup = shooter;
            shooter.Shoot.Use();
            mm.Proceed();
            int difficulty = mm.GetShotDifficulty(shooter);
            dice.SetSeed(177);
            var expected = new Random(177);
            shooter.shooting.AddModifier(new AttributeModifier<int>("Test margin", difficulty - deficit - expected.Next(1, 21)));
            mm.Proceed();
            Check($"Possession after missing by {deficit}", mm.currentOffenseSide, deficit == 14 ? 1 : 0);
            Check("Next offense acts first", mm.currentTurnSide, mm.currentOffenseSide);
            if (deficit == 14)
            {
                Check("Airball skips rebound dice", dice.Roll1D20(), expected.Next(1, 21));
                Check("Airball resets shot clock", mm.ShotClock, MatchManager.NormalOffenseShotClock);
                Check("Defense receives ball", defenseBlocker.hasBall, true);
            }
        }
        dice.SetSeed(null);
        mm.SetInteraction(new ConsoleGameInteraction());
        mm.SetPlayerCounts(3, 1);
        mm.Players[0][0] = passer;
        mm.Players[0][1] = catcher;
        mm.Players[0][2] = offenseBlocker;
        mm.Players[1][0] = defenseBlocker;
        passer.RefreshAll();
        passer.SetHasBall(true);
        var passes = new PassSkill[] { passer.Pass, new PocketPassSkill(passer),
            new LobPassSkill(passer), new CreativePassSkill(passer) };
        foreach (var first in passes)
        {
            passer.StartTurnMobility(10);
            Check("Pass available after refresh", first.Feasible(), true);
            first.Use(1);
            int staminaAfterPass = passer.stamina;
            var mobilityAfterPass = passer.mobility;
            foreach (var repeat in passes)
            {
                Check("Pending pass excludes all pass types", repeat.Feasible(), false);
                repeat.Use(2);
            }
            Check("Original pass and target preserved", passer.PendingPass == first && first.target == catcher, true);
            Check("Rejected passes preserve stamina", passer.stamina, staminaAfterPass);
            Check("Rejected passes preserve mobility", passer.mobility, mobilityAfterPass);
            passer.RefreshAll();
            Check("Turn refresh clears queued pass", !passer.isPassing && passer.PendingPass == null, true);
        }
        Console.WriteLine(failures == 0 ? "\n全部通过 ✔" : $"\n{failures} 项失败 ✘");
        return failures;
    }
}
