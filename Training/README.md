当前训练重心接口已改为 proceed 联合提交，动作编码升级至 104 维、encoding_version=2，旧检查点不兼容。详见 [重心提交说明](docs/PROCEED_FOCUS.md)。

# 桌游训练输入编码器

测试代码和固定输入位于 `tests/`，文档位于 `docs/`，生成文件位于 `artifacts/`。
在本目录运行全部测试：`python -m unittest discover -s tests -v`。完整目录布局见 [项目目录说明](../Kernel/docs/STRUCTURE.md)。

`encoder.py` 读取同一次 Kernel 快照的三个 JSON 文件，输出固定形状 NumPy `float32` 数组。
`environment.py` 提供自动对局的 reset/step/close；`train.py` 默认使用神经网络给候选动作评分并采集轨迹。
`model.py` 定义 QNetwork，`policy.py` 生成候选并选择最高分动作。`train.py` 本身不更新权重；损失函数、优化器和参数更新由 `learning.py` / `learn.py` 实现。
模型结构和大小选择见 [模型说明](docs/MODEL.md)，训练接口的结构、运行方式和协议见 [训练接口说明](docs/BRIDGE.md)。

`learn.py` 默认训练 300 比赛秒内先到 11 分的策略，胜负奖励随结束时间衰减。`train.py` 使用固定权重采集轨迹。两种训练奖励及运行方式见 [训练设计](docs/LEARNING.md)。

```powershell
# 先在 Kernel 中 dotnet build，再在 Training 中执行；输出目录须不存在。
python learn.py --output-dir artifacts/learning/race-to-11-300s-001
```

## 使用

在 Training 目录运行（单独编码仅依赖 `numpy`；神经网络入口需安装 `requirements-neural.txt`）：

```powershell
python -m pip install -r requirements.txt
python encoder.py --input-dir "D:\Board Game\Kernel" --output artifacts/encoder/encoded.npz
```

Kernel 下次运行后生成 `game_state.json`、`feasible_skills_A.json`、`feasible_skills_B.json`。旧 txt 不再作为接口。编号不一致时编码器明确报错，调用方应重读整组文件，不能拼接不同时间的数据。

仓库内附有由 Kernel 验证程序实际生成的示例，可立即运行：

```powershell
python encoder.py --input-dir tests/fixtures/side_b --action examples/move.json --output artifacts/encoder/encoded.npz
python -m unittest -v tests.test_encoder
```

`--action` 可选。可行技能文件只提供模板，不能当作已执行动作。具体动作的格式：

```json
{
  "action_id": "move",
  "actor": {"side": 1, "index": 0},
  "parameters": {"dist": 2.5, "r": 0.03, "angle": 1.2}
}
```

传球参数是 `"j": {"side": 0, "index": 1}`；换防是 `"target": {...}`；自定义技能使用完整 `action_id`（如 `BoardGame.CrashBoardsSkill`）。`proceed` 使用 `actor: null`，无参数。`focus` 使用 `focus: "Mark"/"BoxOut"` 和 `enabled: true/false`。

可选参数省略时保留“未提供”标记，含义是采用引擎默认行为。不会猜测默认值或把省略参数当成明确的零值。向量不直接充当 Kernel 命令，请保留原始动作对象用于执行和训练记录。

## 张量布局

每队最多 5 人；槽位 0–4 为当前决策方，5–9 为对手。人数不足补零，空位用 `player_mask` 区分。坐标保留原球场方向，不做镜像。名称、快照 ID 和版本不输入网络。

| 名称 | 形状 | 含义 |
|---|---|---|
| global_features | [4] | 己方比分/100、对方比分/100、己方是否进攻、倒计时/24 |
| player_features | [10,30] | 位置、朝向、资源、行为、能力、重心、所属方 |
| player_mask | [10] | 球员存在标记 |
| relations | [10,10,2] | 对位和待结算传球，有向关系 |
| skills | [10,46,2] | 拥有、技能自身可用性（未加行动方限制） |
| buffs | [10,27,5] | 同类实例数、是否有层数、总层数/3、是否有计时器、最长剩余刷新次数/10 |
| state_flat | [2784] | 上述六个状态块按表中顺序展开拼接 |
| action | [104] | 仅提供 --action 时输出的具体动作向量 |
| action_mask | [6,48] | 当前可执行的 actor/action；第 6 个 actor 槽位为无执行者 |
| target_mask | [6,48,10] | 动作模板允许的目标 |
| parameter_mask | [6,48,9] | 模板适用的参数 |
| parameter_required | [6,48,9] | 模板必填参数 |
| parameter_bounds | [6,48,3,4] | dist/r/angle 的原单位 min/max/两端是否包含 |
| focus_options | [6,48,4] | Mark/BoxOut/Help/Gamble 的合法选项 |

约束数组用于候选动作生成/筛选，不自动拼进 `state_flat`。不把 `state_flat` 和各状态块同时重复喂给网络。一次样本状态+具体动作共 2888 个数值；批处理时再添加 B 维。

`action` 顺序：48 维动作 one-hot、6 维执行者 one-hot、11 维目标 one-hot（末位无目标）、4 维连续参数 `[dist/20,r/0.1,sin(angle),cos(angle)]`、4 维参数存在标记、4 维重心 one-hot、`[enabled,enabled_present]`。

输出旁的 `*.metadata.json` 提供各数组形状、状态展开偏移、逐项特征名、词表及 SHA256。缩放为固定除数，不截断；能力超过 10、层数超过 3 仍保留其数值。`null` 与零通过存在/适用标记区分。

## PyTorch

```python
import numpy as np
import torch
from encoder import Encoder, to_torch

encoder = Encoder()
state, feasible = encoder.load(r"D:\Board Game\Kernel")
arrays = encoder.encode(state, feasible)
tensors = to_torch(arrays)
x = tensors["state_flat"].unsqueeze(0)  # [1,2784]

# 也可直接读取存档，无 pickle：
with np.load("artifacts/encoder/encoded.npz", allow_pickle=False) as archive:
    state_tensor = torch.from_numpy(archive["state_flat"]).unsqueeze(0)
    action_tensor = torch.from_numpy(archive["action"]).unsqueeze(0)
    q_input = torch.cat([state_tensor, action_tensor], dim=-1)  # [1,2888]
```

## 稳定性与范围

- `vocabulary.json` 是固定注册表，不能按某场比赛出现的技能临时排序。46 种技能条目为 10 个内置命令 + 当前 36 个完整技能类名（允许自定义注册）；加 focus/proceed 共 48 种动作。内置命令和以 custom 注册的同名技能保留独立入口。
- 新技能、Buff 或更大阵容需要显式更新词表/编码版本并适配模型；未知类型、超员、空位引用、非有限数值、跨快照混读会报错。
- 当前每人每种 Buff 使用一个槽位；若出现同类型多个 Buff 实例，会拒绝编码，避免丢失各自的持续时间。需要支持此情况时应升级为实例编码，而非静默合并。
- 动作编码器验证模板中的必填项、区间、枚举、目标和布尔值。这不是对物理路径或随机结算的预测。
- 目前仍不包含 Buff 条件激活等尚未导出的内部状态，因此不能宣称这个输入是完整的 Markov 状态。也不包含 reward、next_state 和终止标记；训练时应另行记录。
- 两份 `tests/fixtures/side_*` 用于验证视角映射，来自同一测试场面，并非一段训练轨迹。重新运行 Kernel 的 `dotnet run --project tests/BoardGame.Tests.csproj` 会生成新的 `artifacts/tests/snapshots/side_*` 供检查。
