# 训练接口

## 启动与使用

在 Kernel 目录编译一次：

```powershell
dotnet build
```

在 Training 目录运行两局自动采集：

```powershell
python -m pip install -r requirements-neural.txt
python train.py --episodes 2 --seed 12345 --config examples/training_config.json --output artifacts/runs/trajectories.jsonl
```

输出文件采用独占创建；换一个输出名即可开始下一次运行，已有轨迹不会被覆盖。
`train.py` 默认使用 QNetwork 对合法候选评分并选择最高分动作，同一网络供双方使用。
未提供 --checkpoint 时为随机初始化，尚未学到策略；本次不执行任何参数更新。
使用 `--policy random` 可恢复带定期 proceed 的随机基线，这个模式只需原 requirements.txt。
神经网络模式会在轨迹旁保存同名 `.model.pt` 权重文件，并记录模型与编码版本。详见 [MODEL.md](MODEL.md)。

```python
from environment import GameEnvironment
from encoder import Encoder

encoder = Encoder()
with GameEnvironment() as env:
    observation, info = env.reset(seed=12345, config={
        "rosters": [[None, None], [None, None]],
        "target_score": 21,
        "max_steps": 200,
        "offense_mode": "normal",
    })
    tensors = encoder.encode(observation["state"], observation["feasible"])
    action = {"action_id": "proceed", "actor": None, "parameters": {}}
    next_observation, rewards, terminated, truncated, info = env.step(action)
```

`GameEnvironment(kernel_dir=..., command=..., timeout=30)` 可指定内核位置、启动命令和响应超时。
默认命令直接执行 Debug 构建的 DLL，不在每局执行编译。Release 构建需要通过 command 指定 DLL 路径。
每个环境供一个调用者顺序使用；并行采集时建立多个环境实例，每个实例都有自己的 C# 进程。

## 配置

| 字段 | 默认 | 含义 |
|---|---|---|
| rosters | 两队各五个 null | 两个数组，每队 1–5 人；null/空字符串使用 RosterLoader 的默认球员，字符串为角色 JSON 路径 |
| target_score | 21 | 任意队达到此分数，本训练任务结束 |
| max_steps | 2000 | 最多执行的操作命令数；防止免费动作循环不推进比赛 |
| offense_mode | normal | 新球权固定选择 normal 或 fast，首次跳球后仍使用普通落位 |

相对角色路径以 Kernel 目录为基准；配置文件的目录不改变路径基准。缺失文件和未知配置字段报错。
跳球、落位与转换对位由固定 `FixedSetupPolicy` 处理，AI 当前只学习普通操作阶段：

- 跳球选基础摸高最高者；普通进攻持球人选基础控球最高者，再以速度、阵容顺序打破平局。
- 持球人按桌游规则放在中线 `(0,0)`。其余球员按基础投篮由高到低放在双侧侧翼 `(20,18)`、`(20,-18)`、底角 `(32,22)`、低位 `(34,-6)`；B 队进攻镜像 x 坐标，少人阵容取前几个位置。角色分配只用基础能力，避免尚未落位时求值依赖位置的 Buff。
- 普通进攻防守按基础对抗、摸高排序配对，在对位人与篮筐之间约 4 英尺处站位，并面向对位人。人数不等时先覆盖不同对手，再增加错开的协防位置。
- 落位对位不消耗行动力，不受上一球权残余行动力限制；比赛中的主动换防仍按技能规则收费。
- 默认 `offense_mode=normal`：首次和之后每个新球权都按上述布局重新落位，16 秒。虽然是现实篮球风格的间距，但重新摆放遵守的是桌游普通进攻规则。
- 显式设置 `offense_mode=fast`：首次仍普通落位；后续球权保留所有位置，24 秒。抢断/防守篮板时由实际获球人持球；没有具体获球人的转换仍沿用内核 0 号持球默认。防守按阵容顺序选择最近的尚未被分配对手，不移动球员；进攻篮板保持原球权，沿用现有结算。
- 不按死球/活球自动切换模式，模式由配置固定。AI 不决定这些初始安排，进入操作阶段后仍可自行移动、传球、换防。
TrainingInteraction 只响应已知提示；新增未知提示会使本局报错退出，不会等待人工输入。

seed 是有符号 32 位整数。Python 的 reset 未指定 seed 时自动生成并记录一个种子。
每局初始化前设置种子；同一规则、运行时、配置、掷骰调用顺序才能复现。轨迹还应与所用代码版本和角色配置文件一起保存。

## 代码职责与复用

```text
train.py / 你的学习程序
    → policy.py：生成候选，调用 model.py 的 QNetwork 评分
    → environment.py：进程生命周期、请求编号、超时、reset/step/close
    → Program.cs 的 train 分支
    → TrainingHost.cs：单行 JSON 协议，日志与响应分流
    → GameAdapter.cs：初始化、奖励、终止、状态和事件
    → ActionExecutor.cs：按现有快照模板校验动作，生成共享命令
    → CommandDispatcher：执行 HandleMove/HandlePass/HandleCustom/... 方法
    → 现有技能与 MatchManager 结算
```

ConsoleCommandLoop 同样调用 CommandDispatcher；没有复制一套技能执行逻辑。
RosterLoader 统一处理训练和控制台的角色加载；训练配置错误会直接失败，控制台仍保留缺失文件时使用默认球员的原行为。
MatchManager 仍为单例，只增加初始化前替换 IGameInteraction 的接入点；Python reset 通过关闭旧进程并创建新进程清理整场比赛。
普通启动不受训练模式的日志重定向和固定交互策略影响。

## 一步的语义

每个 step 是一条命令，不是一个完整回合，也不一定耗费一秒。
移动、投篮准备、传球准备等操作可能保持当前行动方；proceed 交给原内核切换阶段和结算。
触发新球权时，在同一步中自动完成固定策略的落位，再返回下一个普通决策点。

返回 observation 包含：

- decision_side：下一次由哪一队决策；结束时为 null。
- phase：action 或 finished。
- state：现有 schema_version=2 状态。
- feasible：按 A/B 顺序保存的两份现有动作模板，和 state 共用 snapshot_id。

最终状态保留内核可行模板以便编码或截断后的价值估计；是否可以继续执行由 terminated/truncated 决定，结束后 step 会被拒绝。
协议版本为 1，与快照版本、编码器版本分别管理。所有模板和状态均在内存中组合，不需要轮询文件。

rewards 固定按 A/B 排列：`[本步A新增得分 - 本步B新增得分, 相反数]`。
即使最后一个操作来自防守方，投篮得分奖励仍属于实际得分球队。
terminated 表示达到 target_score；truncated 表示尚未结束但达到 max_steps。两者同时达到时以 terminated 为准。
info 包含 episode_id、step_id、seed、acting_side、config、events、termination_reason。
events 中 type 是现有 GameEvent 类名，data 是其按 snake_case 序列化的字段。

## 底层协议

每行一个 JSON 请求，每行一个 JSON 响应。request_id 必须从正数开始严格递增；不允许重放请求。
一个进程只允许初始化一局。

```json
{"request_id":1,"command":"initialize","seed":12345,"config":{"rosters":[[null],[null]]}}
{"request_id":2,"command":"step","action":{"action_id":"proceed","actor":null,"parameters":{}}}
{"request_id":3,"command":"close"}
```

成功响应为 `{protocol_version, request_id, ok:true, result}`。
错误响应为 `{protocol_version, request_id, ok:false, error:{code,message,fatal}}`。
非法动作在执行前拒绝，不增加 step_id，也不推进比赛；Python 抛出 fatal=false 的 KernelError，可修改动作后继续。
合法动作在游戏规则中失败或受阻仍然是一次正常 step；action_accepted 不表示投篮命中或移动达到预期位置。
执行异常可能已经改变状态，因此返回 fatal=true 并关闭进程，必须 reset，不能把这类异常记成正常终止经验。
Python 通信超时也会关闭环境，绝不自动重试动作。stderr 后 100 行通过 recent_logs 获取，并由后台持续读取以免堵塞进程。

动作格式与 encoder.encode_action 一致。可选参数目前只允许省略尾部参数，以保留 CommandDispatcher 的位置参数语义。
动作合法性来自现有可行模板；路径碰撞、随机干扰和实际效果由内核执行决定。

## 验证和已知范围

```powershell
# Kernel
dotnet run --project tests/BoardGame.Tests.csproj
# Training
python -m unittest discover -s tests -v
```

集成测试覆盖控制台与训练命令结果一致、种子重放、独立进程、跨球权落位、非法动作、得分奖励、终止/截断、自定义传球、编码兼容及超时关闭。
自定义传球的待结算实例通过 PendingPass 保存，普通与自定义传球均使用相同的回合结算通路。

状态沿用现有编码器的范围，尚不是完整 Markov 状态，例如没有导出所有 Buff 条件状态及待结算技能身份。
接口本身不实现可学习落位、内核存档恢复或同进程多比赛。模型优化器和经验回放现在由 Training 的 `learning.py` / `learn.py` 提供，详见 [LEARNING.md](LEARNING.md)。
