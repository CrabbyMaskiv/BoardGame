当前版本见 [重心提交说明](PROCEED_FOCUS.md)：动作 104 维、总输入 2888 维、772609 参数。以下为原始 79 维结构的历史说明，旧权重不直接兼容。

# 神经网络动作评分

## 结构与大小

`model.py` 的 `QNetwork` 是状态与动作联合输入的全连接网络：

```text
2784 维状态 + 79 维具体动作
            ↓ 拼接
          2863
            ↓ Linear + ReLU
           256
            ↓ Linear + ReLU
           128
            ↓ Linear，无输出激活
             1：Q(s, a)
```

| 层 | 参数量（包括偏置） |
|---|---:|
| 2863 → 256 | 733,184 |
| 256 → 128 | 32,896 |
| 128 → 1 | 129 |
| 合计 | 766,209 |

FP32 权重约 2.92 MiB，不含 Python/PyTorch 运行时、临时张量或文件格式开销。
第一层占约 96% 参数，将已有的稀疏技能、Buff、球员与动作特征压缩到 256 维。
第二个 128 维隐藏层组合这些特征，再输出一个可正可负的评分。

这是针对当前最多十名球员、固定结构化输入的初始容量选择，不是通过训练验证的最优规模。
256/128 保留了一定的非线性表达能力，且方便 CPU 批量比较候选；继续扩大第一层会明显增加参数量，而目前还没有训练效果证据支持扩大。
先沿用现有编码，避免同时更换表示与决策架构。以后可根据学习曲线和推理耗时调整宽度，或引入共享球员编码等结构。

最后一层不使用 softmax 或 sigmoid：输出不是动作概率，而是计划用于估计当前决策方未来回报的 Q 值。
随机初始化的分数只是任意偏好，不具有可靠的回报意义，也不保证比随机基线强。`train.py` 仅采集固定权重轨迹；真实训练使用 `learn.py`，奖励、更新和评估设计见 [LEARNING.md](LEARNING.md)。

## 怎样选动作

`policy.py` 的 `NeuralPolicy.choose_action`：

1. 读取当前行动方的合法动作模板。
2. 枚举离散参数组合，包括传球目标、重心种类与开关值。
3. 每个含连续参数的组合默认采样两组距离/曲率/角度；连续参数采样在区间内部，避免浮点边界问题。也保留省略尾部可选参数的默认行为候选。
4. 用现有 Encoder 校验并编码候选；状态只编码一次。
5. 将候选组成批次，输入 QNetwork。
6. 选择最高分候选，交给原环境执行；分数相同时取候选顺序中的第一个。

proceed 始终保留为候选。神经网络模式没有额外的强制 proceed 概率；未训练模型可能持续选择免费操作，max_steps 会截断本局。
网络只比较这次生成的有限候选，并未搜索所有连续参数。增加 `--continuous-samples` 可以扩大搜索，但也增加推理和编码开销。
模型输入沿用当前状态，不宣称完整 Markov 性；仍有部分内核状态未导出。固定槽位 MLP 也不天然具有球员排列不变性。

同一模型供 A/B 双方使用；Encoder 将输入转换为当前行动方视角。`learning.py` 在 TD 更新中根据下一行动方是否改变，对 bootstrap 项保留或翻转符号。

## 使用

```powershell
python -m pip install -r requirements-neural.txt

# 默认神经网络：固定初始化种子，无任何学习更新
python train.py --episodes 2 --seed 12345 --model-seed 0 --config examples/training_config.json --output artifacts/runs/neural-run.jsonl

# 使用保存的权重，继续采集（依然不更新）
python train.py --checkpoint artifacts/runs/neural-run.model.pt --seed 12345 --config examples/training_config.json --output artifacts/runs/replay-run.jsonl

# 原随机基线，保留用于比较
python train.py --policy random --config examples/training_config.json --output artifacts/runs/random-run.jsonl
```

`--seed` 控制环境与候选采样；`--model-seed` 单独控制网络初始化。
默认 CPU、一个 PyTorch 计算线程，可用 `--torch-threads` 修改线程数；这里不自动选择 GPU。
双方、所有局都复用同一个模型。每次神经网络运行在轨迹旁独占创建 `.model.pt` 文件，已有文件不覆盖。
`--checkpoint` 加载的是本项目带 metadata 的权重格式，使用 weights_only=True；严格检查架构、编码版本和技能词表指纹。
重放还需要相同游戏配置、代码与运行时版本，单独保存模型不等同保存整个实验。

## 代码位置

- `model.py / QNetwork`：网络层与 forward；forward 本身保留 PyTorch 自动求导能力，便于以后训练。
- `model.py / create_model`：独立种子初始化，不改变调用方的全局 CPU 随机状态。
- `model.py / save_model、load_model`：权重和编码兼容信息。
- `policy.py / candidate_actions`：候选生成。
- `policy.py / NeuralPolicy.choose_action`：eval + inference_mode 下批量评分，选择 argmax。
- `train.py / main`：默认实例化 NeuralPolicy，保存权重及轨迹。
- `train.py / choose_action`：保留原随机基线，仅在 --policy random 时调用。

`NeuralPolicy` 推理不会产生梯度，也不会改变模型权重。`learning.py` / `learn.py` 单独实现 optimizer、Huber loss、backward、目标网络与训练循环。
轨迹 reset 行记录模型信息；step 行的 decision 包含候选数与选中动作的 q_score。

```powershell
python -m unittest discover -s tests -v
```

模型测试检查网络参数量、批量输出、动作输入影响、初始化复现、候选合法性、最高分选择、权重不变、权重读写兼容及真实环境运行。
