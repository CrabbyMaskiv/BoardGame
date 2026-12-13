# 篮球桌游调试工具

实现代码位于 `src/`，独立验证项目位于 `tests/`，规则书位于 [docs/规则书.md](docs/规则书.md)。完整布局见 [目录说明](docs/STRUCTURE.md)。

## 编译运行

### 方法1: 使用 .NET SDK (推荐)

1. 安装 .NET SDK 8.0 或更高版本: https://dotnet.microsoft.com/download
2. 在项目目录运行:
   ```
   dotnet build
   dotnet run
   ```

也可运行 `./build.ps1`（内部调用 dotnet build）。测试是独立项目：

```powershell
dotnet run --project tests/BoardGame.Tests.csproj
```

旧 `dotnet run -- verify` 已移除，测试代码不再编入游戏程序。

## 使用说明

### 训练入口

先运行 `dotnet build`，再从 Training 目录调用 Python 的 `GameEnvironment`。
底层入口是 `dotnet bin/Debug/net8.0-windows/BoardGame.dll train`，使用标准输入/输出上的单行 JSON 协议，日志写标准错误；普通启动进入 `ConsoleCommandLoop`。
控制台和训练端共同复用 `CommandDispatcher` 的命令处理，以及 `RosterLoader` 的角色加载。
训练模式不打开可视化窗口，也不写每步快照文件；状态和动作模板直接复用 SnapshotWriter 的序列化方法。
结构、配置、运行示例和限制见 [训练接口说明](../Training/docs/BRIDGE.md)。

自定义传球与普通传球共同通过 Player.PendingPass 记录待结算技能，快照和回合结算使用该实例，避免口袋传球等自定义技能的目标丢失。

### 可复现掷骰

使用 `dotnet run -- --seed 12345` 在比赛初始化（包括跳球）前设置骰子种子。
不传参数时保持默认随机模式。程序调用可以使用
`DiceManager.Instance.SetSeed(12345)`；再次设置同一值会从序列起点重放，
`DiceManager.Instance.SetSeed(null)` 恢复默认随机模式。
`Roll`、`Roll1D20` 和 `Roll2D6` 共用该随机流。

复现需要相同的规则/运行时版本、初始配置及掷骰调用顺序，种子不是比赛存档。
训练时在每局初始化前设置一次，并记录种子和动作序列；不要每步重新设置。
骰子仍是进程级单例，并行比赛应使用独立进程。

### 启动

运行程序后会提示输入每队球员数量和配置文件路径。
- 输入配置文件路径加载自定义球员
- 直接回车使用默认配置

首次球权使用普通进攻落位；之后每次新球权可选择普通进攻（16秒）或快攻（24秒）。

### 命令

- **move <i> <dist> [r] [angle]** - 移动当前回合队伍的球员i
  - `move 0 5` - 球员0沿当前方向移动5单位（需要有speedUpMarker）
  - `move 1 3 0 0` - 球员1直线向右移动3单位（r=0, angle=0）
  - `move 2 4 0.5 0` - 球员2以曲率0.5向右移动4单位（圆弧运动）

- **accelerate <i> <angle>** - 球员i加速（设置speedUpMarker）
  - `accelerate 0 0` - 球员0向右加速

- **changedirection <i> <angle>** - 球员i变向
  - `changedirection 0 1.57` - 球员0变向向上

- **stop <i>** - 球员i急停，仅在已有加速标记时可用
  - `stop 0`

- **screen <i> [angle]** - 进攻方无球球员花费1点行动力设置掩护，`angle` 为弧度，省略时沿用当前朝向。已在掩护状态时，用 `screen <i>` 免费解除。

- **steal <i>** - 防守球员i对其对位的持球人发动切球
- **matchup <i> <j>** - 防守球员i花费行动力切换为盯防对方球员j
- **focus <i> <mark|boxout> [on|off]** - 独立开关盯防或卡位重心；不带状态时切换。多个重心可同时开启，但相关拼点会受多重重心惩罚。

- **pass <j>** - 当前持球队员传球给当前回合队伍的球员j
  - `pass 1` - 持球队员传球给球员1

- **proceed** - 推进回合（从进攻回合到防守回合，或结算并开始新回合）

- **show <i>** - 显示球员i的详细信息
  - `show 0` - 显示球员0的位置、能力值、体力等

- **exit** - 退出程序

### 场地显示

```
图例:
- 0-4: TeamA 球员（进攻方初始）
- A-E: TeamB 球员（防守方初始）
- >: 球员朝向箭头
- |: 边界和中线
- -: 上下边界
```

### 角度说明

- 0 rad (0°) - 向右
- π/2 rad (90°) - 向上  
- π rad (180°) - 向左
- 3π/2 rad (270°) - 向下

### 拼点输出

每次进行拼点（Contest）时，控制台会自动输出:
- 检定过程（球员名 + 能力 + 骰值 + 修正）
- 拼点结果（双方差值）

## 配置文件示例

参见 `Config/player_debug.json`


### AI 状态快照

每次命令后生成 `game_state.json`、`feasible_skills_A.json`、`feasible_skills_B.json`，均为 UTF-8（无 BOM）的 JSON，`schema_version` 为 2。旧 `.txt` 文件不再更新，编码器也不读取它们。三份文件有相同的 `snapshot_id`；每个文件通过临时文件替换写入，跨文件读取必须检查编号一致，否则重新读取。

- 全局字段：`score`（按 A/B 顺序）、`current_turn_side`、`current_offense_side`、`shot_clock`。
- `teams[].players[]` 保存完整球员状态；`side` 为 0（A）或 1（B），`index` 为队内槽位。空槽位保留为 `null`。
- `matchup_target` 和 `pass_target` 使用 `{ "side": 0, "index": 1 }` 引用球员，无目标为 `null`。`pass_target` 仅表示正在传球时的待结算目标。
- `buffs` 是当前挂载的永久/限时 Buff 数组，例如 `[{ "type": "BoardGame.Buffs.PocketPassCatchBuff", "stacks": null, "turns_left": 1 }]`；无 Buff 为 `[]`。`stacks` 为当前层数（无层数机制时为 `null`，有机制但未积累时为 `0`）；`turns_left` 为距离自动移除剩余的 `RefreshAll` 次数（无计时器时为 `null`，仍可能因事件提前移除）。不包含条件效果的激活状态。
- 失衡实际扣减的行动力计入本回合消耗，并影响随后防守方的行动力；扣减不超过当前剩余行动力。快照不单独导出已消耗行动力。
- `position` 使用英尺，`direction_rad` 和可空的 `speed_up_angle_rad` 使用弧度，数值不再按显示精度舍入。
- `defense_foci` 是字符串数组；`abilities` 是原有无上下文能力值；`feasible_skills` 和 `custom_skills` 分别保存内置/自定义技能的可用布尔值，可用性仍须结合当前操作方判断。

Python 可用 `json.load()` 直接读取，不需要正则表达式拆解状态。


### 可行行动 JSON（schema_version 2）

`feasible_skills_A.json` / `feasible_skills_B.json` 包含 `side`、`current_turn_side`、`current_offense_side`、`is_current_turn` 和 `actions`。等待方的 `actions` 为 `[]`，不将技能自身可用性误报为可以立刻执行。

每个 action 是模板：`action_id`、`command`、`actor`（`{side,index}`）、`skill_id` 和 `parameters`。内置技能 ID 使用命令名，自定义技能使用完整注册名；`proceed` 的 actor 为 `null`。清单包含 `proceed`，并在防守阶段包含 `focus`（Mark/BoxOut，明确的 enabled 布尔值）。

参数描述为以下类型，数组顺序对应技能参数顺序：

- `continuous`：数值 `min`、`max` 和 `min_inclusive` / `max_inclusive`，以及 `optional`、说明 `note`。
- `player`：用 `targets` 列出 `{side,index}` 形式的目标。
- `enum`：`values` 列出字符串选项。
- `boolean`：明确的布尔值。

可选参数省略时按技能原有默认行为执行。移动距离上界仍为估计值，路径碰撞和随机干扰属于执行结果；此清单不保证动作最终达到预期位置。当前接口覆盖命令操作阶段，跳球和落位仍使用原交互流程。

Training 中的 `encoder.py` 将这些文件转为 NumPy float32 数组与 `.npz`，可直接用 PyTorch `torch.from_numpy`。运行示例与张量布局见 `../Training/README.md`。


## 历史回放窗口

原实时场地窗口已替换为历史回放，终端调试不再询问是否打开可视化。
在 Kernel 目录运行：

```powershell
dotnet run -- replay "../Training/artifacts/runs/replay-demo.jsonl"
```

也可以运行 `dotnet run -- replay`，在窗口点击“打开记录”。
左/右方向键切换上一步/下一步，Home/End 跳到开头/结尾，空格播放或暂停（每步500毫秒）。
顶部下拉框选择对局，底部进度条跳步。第0步为初始状态，第n步为第n个操作后的状态。
右侧展示动作、奖励、事件、评分及完整球员状态，橙色圆环表示持球者。
回放直接读取记录快照，不执行规则或重新掷骰。缺失的移动路径、碰撞体和骰子明细不会被推测。
示例记录为随机策略的200步对局，比分0:2，因max_steps截断，并非训练后的模型表现。

每次跳步后详情自动回到顶部。新轨迹的 info.terminal_output 保存本步完整内核终端输出，回放在动作下方显示。旧记录无法补回未保存的日志。含日志示例：`../Training/artifacts/runs/replay-demo-with-logs.jsonl`。
