# Neural action scoring

The [base model](PROCEED_FOCUS.md) uses 104 action features, 2,888 total inputs, and 772,609 parameters. The [default race-to-11 task](LEARNING.md) adds four time and command features. The architecture below documents the original 79-feature version. Its weights are incompatible with the current input layer.

## Architecture and size

`QNetwork` in `model.py` is a fully connected network that takes a state and a concrete action together.

```text
2,784 state features + 79 action features
            ↓ Concatenate
          2863
            ↓ Linear + ReLU
           256
            ↓ Linear + ReLU
           128
            ↓ Linear, no output activation
             1   Q(s, a)
```

| Layer | Parameters including biases |
|---|---:|
| 2863 → 256 | 733,184 |
| 256 → 128 | 32,896 |
| 128 → 1 | 129 |
| Total | 766,209 |

FP32 weights occupy about 2.92 MiB, excluding Python and PyTorch runtime memory, intermediate tensors, and file overhead.
The first layer holds about 96% of the parameters and compresses sparse skill, buff, player, and action features into 256 values.
A second hidden layer combines them into 128 features before producing a signed scalar score.

This initial capacity targets fixed structured inputs for up to ten players. Training has yet to establish an optimal size.
Widths of 256 and 128 support nonlinear features and efficient CPU batches. A wider first layer would add many parameters without evidence of better results.
Keeping the encoding stable isolates changes to decision architecture. Future work can use learning curves and inference time to tune widths or introduce a shared player encoder.

The final layer omits softmax and sigmoid because the Q-value estimates future return for the decision maker. It can fall outside the probability range.
Randomly initialized scores express arbitrary preferences and may perform worse than random play. `train.py` collects fixed-weight trajectories. Use `learn.py` for training. See [learning design](LEARNING.md) for rewards, updates, and evaluation.

## Action selection

`NeuralPolicy.choose_action` in `policy.py` follows these steps.

1. Read the acting side's legal action templates.
2. Enumerate discrete parameter combinations, including pass targets, focus types, and switches.
3. By default, sample two sets of distance, curvature, and angle for each continuous combination. Sample inside the intervals to avoid floating-point boundary errors. Include candidates that omit trailing optional arguments to use engine defaults.
4. Validate and encode candidates with the existing encoder. Encode the state once.
5. Batch the candidates and run QNetwork.
6. Send the highest-scoring candidate to the environment. Break ties by choosing the first candidate in generation order.

`proceed` is always available. The neural policy has no forced probability of advancing. An untrained model may repeat free actions until `max_steps` truncates the game.
An integer `--continuous-samples N` requests N random joint draws per actor and discrete choice, plus optional defaults.
In `learn.py` and `train.py`, `--continuous-samples product` instead draws distinct combinations of parameter bins.
The budget is the product of the bin counts divided by the number of continuous dimensions, rounded up.
An ordinary move uses 12 angular sectors, 5 distance bins and 4 curvature bins, giving 80 candidates.
An accelerated move has a fixed direction and uses 6 distance bins and 4 curvature bins, giving 12 candidates including a straight move.
Distance bins span the current legal interval. Spin shots use one angular sector per 30 degrees of their feasible arc, rounded up to at least one.
Trailing defaults count toward the budget. Each sampled value is drawn inside its bin using the candidate RNG.
The setting applies to neural decisions in rollouts and evaluation. Replay stores the resulting next-action vectors.
Hidden engine state limits the Markov property of observations. A fixed-slot MLP also lacks inherent invariance to player permutations.

Both teams share one model. The encoder uses the acting side's perspective. During TD updates, `learning.py` reverses the bootstrap sign when control changes sides and preserves it otherwise.

## Usage

```powershell
python -m pip install -r requirements-neural.txt

# Default neural policy with a fixed initialization seed and no learning updates
python train.py --episodes 2 --seed 12345 --model-seed 0 --config examples/training_config.json --output artifacts/runs/neural-run.jsonl

# Collect more trajectories with saved weights, still without updating them
python train.py --checkpoint artifacts/runs/neural-run.model.pt --seed 12345 --config examples/training_config.json --output artifacts/runs/replay-run.jsonl

# Original random baseline for comparison
python train.py --policy random --config examples/training_config.json --output artifacts/runs/random-run.jsonl
```

`--seed` controls the environment and candidate sampling. `--model-seed` independently controls network initialization.
The default is CPU execution with one PyTorch compute thread. Adjust `--torch-threads` to change the count. GPU selection is manual.
Both sides reuse one model across games. Each neural run creates an exclusive `.model.pt` file beside the trajectory and refuses to overwrite existing files.
`--checkpoint` loads the project's metadata-bearing weights with `weights_only=True`. It checks architecture, encoding version, and the skill vocabulary fingerprint strictly.
Reproduction also requires matching game configuration, code, and runtime versions. Save these alongside the model.

## Code map

- `model.py / QNetwork` defines the layers and a forward pass that supports PyTorch autograd.
- `model.py / create_model` initializes from an independent seed without changing the caller's global CPU random state.
- `model.py / save_model, load_model` handle weights and encoding compatibility.
- `policy.py / candidate_actions` generates candidates.
- `policy.py / NeuralPolicy.choose_action` scores batches under `eval` and `inference_mode` and returns the argmax.
- `train.py / main` creates the default NeuralPolicy and saves weights and trajectories.
- `train.py / choose_action` runs the original random baseline only for `--policy random`.

`NeuralPolicy` inference produces no gradients or weight changes. `learning.py` and `learn.py` implement the optimizer, Huber loss, backward pass, target network, and training loop separately.
Trajectory reset rows record model details. Each step's `decision` includes the candidate count and selected `q_score`.

```powershell
python -m unittest discover -s tests -v
```

Model tests cover parameter counts, batched outputs, sensitivity to action inputs, reproducible initialization, candidate legality, highest-score selection, unchanged weights, save/load compatibility, and live environment execution.
