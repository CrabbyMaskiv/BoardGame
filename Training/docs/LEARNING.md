当前动作接口已升级为 proceed 联合重心提交，详见 [PROCEED_FOCUS.md](PROCEED_FOCUS.md)。下述两轮实验采用旧 79 维动作，不能直接作为新版检查点加载。

# Q 网络训练

`learn.py` 现在执行真实参数更新；`train.py` 仍用于固定模型/随机策略的轨迹采集与回放。两者共享 `model.py`、编码器、候选生成及 Kernel 环境。

## 默认训练模式：300 秒内抢 11 分

`examples/race_to_11_config.json` 配置目标分数、比赛时间上限、胜利奖励半衰期及单局命令上限。每次防守方 `proceed` 结算累计 1 比赛秒。球权转换会重置进攻倒计时，整场时间继续累加。300 秒内先到至少 11 分的一方获胜，同一秒达标优先判胜。

胜方奖励为 `exp(-a*t)`，败方奖励取相反数。进行中及截断时双方奖励均为 0。默认半衰期为 150 秒，即 `a = ln(2)/150 ≈ 0.004621 / 秒`。每局最多 6000 条命令以限制不推进比赛时间的循环。时间和命令截断的 TD 目标均为 0，默认 `gamma=1`。总训练步数预算用尽时，未结束对局的最后一条转移仍保留后续估值。

启用 `learn.py --timeout-score-pace-reward` 后，只有打满比赛时间且比分不相等的额外截断会产生奖励。以领先方得分 `x`、目标分数 `S`、实际比赛用时 `T` 计算预计达标时间 `t = T*S/x`，领先方获得 `exp(-a*t)`，落后方取负值。平局与命令上限截断仍给 0。已有时限截断的 TD 更新只使用这笔即时奖励。评估仍只将达到目标分数记作正式胜负，另在 `terminal_reward` 记录超时奖励；`nonzero_reward_transitions` 也会计入含非零奖励的时限截断。该选项改变训练目标，回放前后结果宜使用相同奖励规则比较。`pretrain.py collect` 的旧数据格式需要超时回报为零。

训练与评估默认每个进攻或防守行动阶段各允许 6 条普通命令，由 `max_actions_per_phase` 控制。计数覆盖当前行动方全队，包括 `screen` 等免费技能。达到上限后只提供 `proceed`，防守方仍可随它提交 `defense_foci`；进入下一阶段重新计数。

默认模型附加累计比赛时间、剩余比赛时间、剩余命令数和当前阶段剩余操作数，共 2788 维状态及 104 维动作。`learn.py --checkpoint` 加载旧版 2787 维模型时会为新增输入补一列零权重，其余权重保留。可用 `train.py --config examples/race_to_11_config.json` 回放相同规则。训练与评估日志记录 `forced_proceeds`，即操作用尽后提交的推进次数，同时记录场上得分、比赛时间及结束原因。

`--env-workers 4` 会在训练时并行推进最多 4 场独立对局，所有转移写入同一个经验回放池，由一个 Q 网络统一更新。`--steps` 仍是所有对局合计的环境步数。`--torch-threads` 控制 PyTorch 的 CPU 计算线程数。建议先用 `--env-workers 4 --torch-threads 1` 测吞吐，再比较其他组合。候选编码、优化和留出评估仍由主进程顺序处理。并发数会影响经验进入回放池的顺序，比较条件时请记录这个参数。

`learn.py --randomize-setup` 使用对局种子将配置中的两份阵容合成一个球员池，无放回重分到 A/B，保持原配置的两队人数。启用后两份阵容合起来需要是互不重复的球员配置。开局和后续普通进攻重新落位时，随机选择初始持球人（仍位于中线附近）、扰动进攻站位、随机分配防守对位，并在对位目标附近布置防守球员。快攻保留原位置和持球人，只重新分配对位。掷骰、分队和落位分别维护随机流。留出评估同一个种子的两局用同一组阵容并交换 A/B，训练前后使用同一组留出条件。对局日志和评估文件会保存实际阵容。运行前在 Kernel 目录执行 `dotnet build`。

## 净得分基线的奖励与目标

对一次已接受并执行的命令，先按固定 A/B 队计算：

```text
r_A = (A_after - A_before) - (B_after - B_before)
r_B = -r_A
```

两分球为 +2/-2，三分球为 +3/-3，罚球依实际计分。没有传球、移动、抢断、投篮尝试、终局胜负或操作次数附加奖励，不裁剪净得分。逐步校验 Kernel 返回值与比分变化相符。

Q(s,a) 表示当前行动方执行动作后的期望折扣净得分。双方共用一个网络；防守方 proceed 导致进攻方得分时，防守方样本获得负奖励。不会把奖励误给最后触发结算的人。

Double DQN 的一步目标：

```text
a* = argmax_{a in sampled_legal_candidates(s')} Q_online(s',a)
sign = +1（下一行动方与本步相同），否则 -1
y = r                          if terminated
y = r + gamma * sign * Q_target(s',a*) otherwise
loss = mean Huber(Q_online(s,a), stop_gradient(y))
```

符号取决于行动方，不取决于攻防身份或球权是否改变。同队可能执行多条命令，不能每一步都翻转符号。在线网络挑选下一动作、目标网络评价该动作，以降低单网络取最大值的过估计偏差。

真正达到 target_score 的终局不 bootstrap。环境 max_steps 截断以及本次总步数预算用尽，都保留最后状态的 bootstrap，不当成败局。截断的 observation.decision_side 为 null，编码时使用 state.current_turn_side 和仍保留的合法模板；从不向已结束环境继续发送动作。

## 初始实验配置

使用 examples/net_score_config.json：Curry/Klay 对 LeBron/Kyrie 的 2v2，隔局交换两队所在 A/B 方，普通进攻固定落位，先到 11 分，单局最多 1000 条命令。保持这批实验目标分数不变，因为现有编码没有 target_score 特征。

| 参数 | 默认值 |
|---|---:|
| 总采集步数 | 12000 |
| gamma | 0.99，每条命令折扣一次 |
| 优化器 | Adam，学习率 0.0001 |
| batch size | 64 |
| replay capacity | 10000，均匀抽样 |
| warmup | 512 条转移 |
| 更新频率 | 每 4 条环境命令更新一次 |
| 目标网络硬同步 | 每 250 次梯度更新 |
| 梯度范数上限 | 10 |
| 探索率 | 1.0 线性降至 0.1，10000 步衰减 |
| 连续动作候选 | 每种离散参数组合采样 4 组 |
| 检查点 | 每 2000 步及结束时 |
| 设备 | CPU，1 个 PyTorch 线程 |

网络不改动：2784 状态 + 79 动作 → 256/ReLU → 128/ReLU → 1，766209 参数。使用 Huber loss 减少大 TD 误差的影响；检查 loss、Q 值和梯度是否有限，异常直接失败，不静默写入无效样本。

一步折扣 0.99 的有效尺度约 100 条命令，不是 100 秒。多次配合会被多折扣，这是首版基线的明确取舍。后续可单独研究按比赛时间折扣，但需同时修改 TD 目标和相应状态/时间定义。

## 动作、探索和回放

离散动作与目标枚举，距离/方向/曲率继续使用连续值。对每个状态采样有限候选并批量评分，不建立移动网格，也不宣称求出了连续空间的全局最大值。采样沿用 policy.py 的区间内部 10%～90%，包含省略尾部可选参数的默认行为。

epsilon 概率下探索：30% 选择 proceed，其余均匀选择一个候选；其余时间选最高 Q。这是探索分布，不是奖励，也不强制贪心策略推进。只移除基础 focus 中设置为当前已有值的无效动作，不去掉有延迟效果的战术动作。切换不同重心仍可能循环，记录截断率和动作计数观察此问题。

一条 replay 样本保存编码后的 state/action/reward/next_state、下一状态的合法候选编码、same_side、terminated、truncated。下一候选在采集时采样并缓存，避免重复解析；TD 更新只在这个合法子集上取最大值。随机搜索本身是近似，会漏掉更好的连续参数。

双方由同一个在线网络 epsilon-greedy 自我对弈，双方样本都进入 replay。目标网络与回放帮助稳定，但不能保证自我博弈收敛或无遗忘。普通回放默认均匀抽样。

### 可选的终局经验回放

`--terminal-replay-samples 4` 在默认 `--batch-size 64` 下启用 **60 条普通样本 + 4 条终局池样本**。每场并发对局独立保留最近 32 条环境转移；只有达到目标分数的真正终局才把该片段加入终局池。超时、命令上限及总训练预算截止不入终局池，普通池仍照常接收这些转移。可用 `--terminal-replay-window` 调整片段长度，`--terminal-replay-capacity` 调整池容量（默认 4096 条转移，按先进先出淘汰）。

两个池各自均匀抽样，同一条转移在一个 batch 里至多用一次；终局池不足时，普通池补到完整 batch。终局池包含双方行动的原始转移，因此最后一次防守 `proceed` 和之前的投篮或跑位都能参与训练。只有真正终止的那条转移有直接胜负奖励，其余仍通过一步 TD 传递价值。这是一种固定比例的事件分层抽样；它有意改变训练样本权重，因而仍可能改变学到的策略。评估的比赛规则、奖励和选动作方式沿用现有实现。两个池都仅保存在本次训练的内存中，`--checkpoint` 只热启动模型权重。

进度和训练摘要中的 `terminal_replay` 记录当前池大小 `size`、累计入池对局数 `archived_episodes`、累计使用的终局池样本 `samples_drawn`，以及其中实际带非零即时奖励的 `nonzero_samples_drawn`。顶层 `nonzero_reward_transitions` 仍统计环境中新产生的胜负样本，一条经验反复抽到不会增加这个值。

### 用完整对局的蒙特卡洛回报预训练 Q 网络

在正式 Double DQN 续训前，可以先用冻结的 `5v5-003-control/latest.pt` 生成完整自我对弈数据，再从同一份权重开始拟合实际回报。采集沿用 300 秒抢 11 分的 5v5 配置，逐局交换 A/B 阵容，默认以 `epsilon=0.1` 增加动作多样性。保存所有胜负局，以及独立随机保留约 25% 的超时局。每局一个压缩数据文件，记录逐步状态向量、实际执行的动作向量、行动方和双方终局奖励。采集结果可重复用于多个拟合实验。

拟合使用现有规则的终局回报。因为中间奖励为 0、`gamma=1`，所以每步目标为 `G_t = terminal_rewards[acting_side_t]`。例如 150 秒获胜时，赢家实际执行过的动作目标为 `+0.5`，输家为 `−0.5`，超时双方为 `0`。行动方以动作执行前的状态为准。该目标是采集策略跑完后的观测回报，价值估计会受到后续动作、对手及筛选保留胜负局的影响。它用于初始化价值估计，仍需用新种子对打验证是否改善了选动作。

`fit` 按整局划分训练与验证数据，用 Huber 损失拟合 `Q(s,a)`。`summary.json` 记录拟合前后的验证误差、数据划分和所选轮次，`latest.pt` 是拟合轮次中验证 loss 最低的权重，可直接交给 `learn.py --checkpoint`。采集和拟合使用不同输出目录。下面两条命令在 Training 目录运行，目录需为新目录。

```powershell
python -u pretrain.py collect --config examples/race_to_11_5v5_config.json --checkpoint artifacts/learning/race-to-11-5v5-003-control/latest.pt --output-dir artifacts/pretrain/5v5-mc-data-001 --games 80 --seed 20261511 --epsilon 0.1 --keep-timeout 0.25
python -u pretrain.py fit --dataset artifacts/pretrain/5v5-mc-data-001 --checkpoint artifacts/learning/race-to-11-5v5-003-control/latest.pt --output-dir artifacts/pretrain/5v5-mc-fit-001 --epochs 5 --batch-size 256 --learning-rate 0.00003 --validation-fraction 0.2
```

采集默认额外写出 `matches.jsonl` 和 `balance.json`。前者每局一行，含种子、A/B 阵容映射与球员名字、开球球权、比分、结束原因、逐次得分、攻防动作统计和被迫推进次数。后者按阵容、座位及两者交叉汇总胜、负、超时、分差、每 100 秒得失分和每个已开始球权的得失分。阵容编号按配置的 `rosters` 顺序；座位 0/1 分别为 A/B。球权计入开局和对局中实际开始的进攻，包括超时前未打完的球权。终局指令中为下一回合初始化的球权不计。

需要复盘具体操作时，在 `pretrain.py collect` 后加 `--log-steps`。脚本会另写 `match_steps.jsonl`，每个步骤记录动作参数、前后比分与球员位置、球权、时钟、内核事件和内核文本日志。平衡统计和步骤日志覆盖全部比赛，包括未作为拟合样本保留的超时局。进攻动作计数记录指令选择次数，具体出手结算可查看步骤日志。该统计反映采集策略和参数下的对局表现。

理论参考为 Sutton & Barto（2018）第 5 章的[蒙特卡洛方法](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf#page=127)。[Deep Q-learning from Demonstrations](https://arxiv.org/abs/1704.03732) 也是先利用已采集数据改善初始性能的相关工作，本入口只对实际回报做监督回归。

### 学术方法与参考文献

| 方法 | 在本项目中的用法 | 原始论文或相关研究 |
|---|---|---|
| 时序差分（TD）与 Q-learning | 用真实的一步转移更新 `Q(s,a)`，并从下一状态的候选动作价值估计未来回报。表格 Q-learning 的收敛条件不能直接套到这里的神经网络和有限候选集。 | Sutton (1988), [Learning to Predict by the Methods of Temporal Differences](https://doi.org/10.1007/BF00115009)；Watkins & Dayan (1992), [Q-learning](https://doi.org/10.1007/BF00992698) |
| 经验回放与 DQN | 用神经网络近似 Q 值，从历史经验组批，定期同步单独的目标网络。训练用 ε-greedy 探索，评估从实际候选里选最高 Q。训练探索时提高 `proceed` 概率是本项目的选择。 | Lin (1992), [Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching](https://doi.org/10.1007/BF00992699)；Mnih et al. (2015), [Human-level Control through Deep Reinforcement Learning](https://www.nature.com/articles/nature14236) |
| Double DQN | 在线网络选下一动作，目标网络给该动作估值，以减轻把估值误差也最大化的问题。 | van Hasselt, Guez & Silver (2016), [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461) |
| 零和马尔可夫博弈与自我对弈 | 同一网络执掌双方，输入以当前行动方为视角。下一决策仍由同队作出时保留符号，换队时翻转未来价值；模型不做树搜索。 | Littman (1994), [Markov Games as a Framework for Multi-Agent Reinforcement Learning](https://aima.eecs.berkeley.edu/~russell/classes/cs294/f21/papers/Littman_ICML94_Markov_Games.pdf)；Silver et al. (2017), [Mastering the Game of Go without Human Knowledge](https://www.nature.com/articles/nature24270)（自我对弈的相关例子） |
| 参数化动作空间 | 离散选择球员、技能和目标，为距离、方向等连续参数采样合法候选，再输入 `Q(s,a)` 打分；这是对连续最大值的近似。 | Hausknecht & Stone, [Deep Reinforcement Learning in Parameterized Action Space](https://arxiv.org/abs/1511.04143)（混合动作空间）；Kalashnikov et al. (2018), [QT-Opt](https://proceedings.mlr.press/v87/kalashnikov18a.html)（连续动作中通过随机优化最大化 Q；本项目使用更简单的候选采样） |
| 有限时域与截断 | 真实比赛时限属于任务规则，因此剩余时间进入模型，限时结束后无后续价值；训练总预算用尽只是停止采集。抢 11、150 秒奖励半衰期、6 次阶段操作上限属于本项目的规则和实验设置。 | Pardo et al. (2018), [Time Limits in Reinforcement Learning](https://proceedings.mlr.press/v80/pardo18a.html) |
| MLP 与 ReLU | 把定长状态向量和单个动作向量拼接，经过两层全连接 ReLU 后输出一个 Q 值。球员槽位、关系编码和掩码由游戏规则决定。 | Nair & Hinton (2010), [Rectified Linear Units Improve Restricted Boltzmann Machines](https://icml.cc/2010/papers/432.pdf)（ReLU 的早期论文） |
| Adam 与 Huber 损失 | 用 Adam 更新权重，以 Smooth L1（`beta=1` 时等价于 Huber）计算 TD 损失，并限制梯度范数。 | Kingma & Ba (2015), [Adam](https://arxiv.org/abs/1412.6980)；Huber (1964), [Robust Estimation of a Location Parameter](https://doi.org/10.1214/aoms/1177703732) |
| 事件分层与终局片段回放 | 以达成目标分数为事件，优先保留其前序片段，并给该池固定的 batch 配额。这个版本没有实现按 TD 误差动态设权、重要性采样校正或多步回报。 | Kompella et al., [Event Tables for Efficient Experience Replay](https://arxiv.org/abs/2211.00576)（最相近的设计）；Schaul et al. (2016), [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952)；Brittain et al., [Prioritized Sequence Experience Replay](https://arxiv.org/abs/1905.12726)（相关方法） |
| 并行采样 | 多个独立内核进程同步推进，将经验交给同一个 learner。 | Horgan et al. (2018), [Distributed Prioritized Experience Replay](https://arxiv.org/abs/1803.00933)（多采样器与独立学习器的相关设计，本项目没有使用其异步优先回放算法） |

## 运行

先在 Kernel 目录 `dotnet build`，然后在 Training：

```powershell
python learn.py --config examples/net_score_config.json --output-dir artifacts/learning/net-score-001
```

输出目录必须不存在，防止覆盖旧实验。小规模 smoke：

```powershell
python learn.py --config examples/net_score_config.json --output-dir artifacts/learning/smoke --steps 100 --warmup 16 --batch-size 8 --eval-games 0
```

`--checkpoint .../latest.pt` 是权重热启动：新建 replay、优化器和探索进度，不是精确断点恢复。检查点同时保存 target 和 optimizer 状态供后续扩展，但首版没有恢复入口，也不保存 replay。推理加载仍兼容原 `model.load_model` 和 `train.py --checkpoint`。

## 输出与评估

- manifest.json：全部参数、阵容、奖励定义、编码词表指纹、源码/角色文件/实际 DLL 的 SHA256、运行时版本。
- initial.pt / step_XXXXXXX.pt / latest.pt：模型及训练状态，临时文件写完后替换；旧实验目录不会被覆盖。
- metrics.jsonl：每次优化的 loss、平均 Q、目标、绝对 TD 误差、梯度范数；每 250 步进度；每局比分、动作计数、终止/截断/预算截止标记。
- summary.json：完成状态、总步数、优化次数、有得分变化的转移数、最近一次更新指标。
- evaluation_before.json / evaluation_after.json：同一批留出的种子、相同随机基线对手，不进行梯度更新。默认 4 局，成对交换阵容和 A/B 位置；每局上限 400 步。仅真实终局计胜负，截断局单列，也报告所有局的净得分。

自我对弈双方总奖励恒为零，因此不以双方总奖励判断是否进步。小规模 4 局评估只能检查方向，不能证明胜率提升；未结束的局也不能按当前领先判胜。正式结论需要更长评估、更多种子和固定历史对手。

第一轮是训练流程和信号有效性的基线：应首先确认发生了真实得分、梯度更新和权重变化，其次看相对独立对手的结果。当前状态仍遗漏一些条件 Buff 内部状态，候选搜索也有限；这些是训练效果的已知限制，不通过额外奖励掩盖。

## 验证

```powershell
python -m unittest -v tests.test_learning
python -m unittest discover -s tests -v
```

测试覆盖同队/换队的 TD 符号、真正终局与截断、online 选动作而 target 评价、目标网络冻结与同步、真实梯度更新、回放覆盖、无效 focus 排除、真实 Kernel 训练、检查点兼容和总步数预算。

## 2026-11-21 首轮实际结果

目录：`artifacts/learning/net-score-20261121-001/`。运行默认 12000 步，共 2873 次梯度更新、13 段对局（1 局达到目标分数、11 局达到环境步数上限、最后 1 局被总训练预算截止）。17 条转移有非零奖励，训练对局总计 47 分。116095 个参数元素相对初始化改变，全部权重有限。

训练前后各 4 局固定随机对手评估均为 0:0、400 步截断，不能据此宣称胜率或净得分改善。训练中 focus 操作共 2999 次，尽管过滤了重复设置同一值，来回切换仍可能出现。奖励极稀疏（约 0.14% 转移非零），首轮证明了数据与优化流程可运行，尚未得到有效篮球策略。下一轮应单独比较更充分的探索、动作循环处理和候选质量，保持净得分奖励，避免用新增行为奖励掩盖问题。
