# 5v5 Double DQN training

Both teams share one Q-network during self-play. Each game randomizes the rosters, starting positions, and defensive matchups. The first team to reach 11 points wins. Games end after 300 game seconds or 6,000 commands. [Match settings](../examples/race_to_11_5v5_config.json)

## Run training

Run this in PowerShell from the `Training` directory with [the neural network dependencies](../requirements-neural.txt) installed. Build the Kernel before the first run and after changing its code.

```powershell
dotnet build ../Kernel/BoardGame.csproj

python -u learn.py --config examples/race_to_11_5v5_config.json --architecture roles `
  --checkpoint artifacts/learning/5v5-random-setup-028-roles/step_0095000.pt `
  --output-dir artifacts/learning/5v5-random-setup-029-roles `
  --steps 200000 --seed 20299111 --eval-seed 21293111 `
  --randomize-setup --hybrid-reward --shot-clock-urgency --basket-relative `
  --gamma 0.999 --n-step 14 --position-potential 0.02 --shot-potential 0.02 `
  --learning-rate 5e-6 --batch-size 128 --warmup 10000 --replay-capacity 240000 `
  --scoring-replay-samples 8 --scoring-events-per-slot 16 `
  --terminal-replay-samples 8 --terminal-games-per-slot 4 `
  --epsilon-start 0.20 --epsilon-end 0.10 --epsilon-decay-steps 120000 `
  --fast-training --env-workers 4 --eval-workers 8 `
  --checkpoint-every 5000 --eval-games 32 --match-logs
```

The example uses run 028 as a starting point. Choose a new output directory
and omit `--checkpoint` if you want to train from scratch.
Each run saves its resolved arguments in `manifest.json`.

- `--steps` counts accepted commands across all games on all four workers. A defensive `proceed` advances the game clock by one second.
- The neural candidate generator and random opponent sample directions uniformly over a full turn, including headings near zero. Distance and curvature retain their 10% safety margins. Use the new run's initial evaluation as the baseline when comparing checkpoints trained before this change.
- `--shot-clock-urgency` adds `1 / (shot_clock + 1)` alongside the existing linear shot clock. When upgrading a checkpoint, the trainer initializes only the new input weights to zero. Subsequent loads detect the feature automatically.
- All models use the [offense-oriented court frame](../README.md#tensor-layout). The neural sampler draws full-turn directions in this frame and converts them to world angles for the Kernel. Restricted spin arcs already use world bearings. The random opponent continues to sample in world coordinates.
- `--basket-relative` appends ten distances to the basket under attack, in the existing player order, divided by 92 feet. It adds the sine and cosine of the explicit action angle minus the actor’s bearing to that basket. Missing players, omitted angles and undefined bearings use zeros. Upgrading a checkpoint preserves existing weights and initializes the 12 new input columns to zero. Later loads detect these features automatically.
- `--gamma` discounts training returns per command within one match, including both teams' actions. The hybrid default is 1. To compare with run 009, change only `--gamma 1` to `--gamma 0.999` and use a fresh output directory. A reward 1,000 commands away then retains about 37% of its value. Evaluation reports undiscounted returns for comparison across runs.
- `--n-step 14` counts commands within one match. Each side can issue six actions and one `proceed`, so a shot can receive its result in the same TD target even when both sides use the full allowance. Use `--n-step 1` for a one-step comparison. Hybrid training defaults to 14 and other modes default to 1.
- `--checkpoint` loads weights and starts a fresh optimizer, replay buffer, and exploration schedule. Omit this line to train from scratch.
- New checkpoints record `court_frame=offense_positive_x_v1`. Compatible older weights without a frame tag load unchanged. Leftward possessions now use the rotated inputs, so repeat the initial evaluation before comparing results. Regenerate pre-encoded datasets and setup labels when migrating from world coordinates.
- Add `--restore-learner` to a training checkpoint to restore the target network, Adam moments and cumulative update count as well. The CLI learning rate applies. Replay, current matches, random streams and local step numbering restart. Set the remaining step budget and epsilon schedule explicitly. Use a fresh training seed and set `--eval-seed` to the original first evaluation seed to keep the same evaluation matchups.
- `--output-dir` must be new. Increment the run number and choose a fresh training seed for each experiment.

### Buff checkpoint compatibility

Frozen v2 policies and `--restore-learner` use the original input layer. An adapter reconstructs the old five channels from v3 counts, preserving the original stack scaling and maximum timer. Restored learners retain the old feature set and optimizer. The loader leaves pool files and ratings untouched.

A weights-only warm start projects the first layer onto the compact slots. Newly observable activations start with zero weight. For repeated timed effects of one type the projection adds each timer contribution, so scores can differ from the old maximum-timer formula. Regenerate pre-encoded datasets for the new state width.

## Epsilon exploration

During an exploratory decision, the learner reserves 30% probability for `proceed`
and chooses uniformly among its available focus plans. If only `proceed` is legal,
it always advances the phase. Otherwise, the remaining 70% goes to player actions.

1. Choose uniformly among players with a legal action.
2. Choose uniformly among that player's feasible action IDs.
3. For an action requiring a target, choose uniformly among its eligible players.
4. Choose uniformly among the remaining encoded candidates. The configured
   [continuous sampler](MODEL.md#action-selection) supplies the parameter sets.

This keeps additional movement samples from increasing the probability of choosing
the player or movement itself. Greedy decisions and Double DQN bootstrapping still
score all candidates.

## Choosing the network

For a fresh comparison, omit `--checkpoint` and use separate output directories. Keep the seeds, Kernel build, setup, training schedule, and evaluation settings identical. The trainer reads the saved architecture by default. The supported architecture change is a weights-only upgrade from `roles` to `attention`.

With the optional clock, phase budget, urgency, and basket features enabled, all networks accept 2,029 state values and 106 action values.

| Training option | Player encoding | Q head hidden widths | Trainable parameters |
| --- | --- | --- | ---: |
| `--architecture mlp` (default) | Flat state and action | 256, 128 | 579,841 |
| `--architecture shared` | Shared player and matchup layers | 256, 128 | 326,945 |
| `--architecture roles` | Two shared layers and two layers specific to offense or defense | 256, 128, 128 | 426,145 |
| `--architecture attention` | Role networks with independent cross-attention and teammate attention for each team | 256, 128, 128 | 491,683 |

### Player encoders

- The `shared` model uses the same 181 to 128 projection for each occupied player slot. A second shared layer combines that result with the assigned opponent's first projection, producing 128 values.
- The `roles` model first maps every player through 181 → 128 → 128. Team possession determines which independent 257 → 128 → 128 branch runs, including during defensive actions. Each hidden layer uses ReLU.
- An attacker receives their own features, the mean features of assigned defenders, and the assigned defender count divided by five. This count includes distant defenders. A defender receives their own features, the assigned attacker's features, and an assignment flag. Missing assignments contribute zeros. Only links from the current defense to the current offense count.
- The scoring head receives six 128-value vectors for the actor, action target, ball handler, pending pass receiver, own team mean, and opposing team mean. Absent roles contribute zeros. Each team mean includes all present players on that side.
- The game context and action each contribute 64 values. Player indices select embeddings. Defensive focus choices are paired with their defenders before averaging. Reordering players and all corresponding references preserves scores up to floating-point rounding.
- All player models pool the updated team embeddings by masked mean and map 896 inputs to one Q value.

### Attention and checkpoint upgrades

Use `--architecture attention` with a fresh run or an existing `--checkpoint` from the roles architecture. Omit `--restore-learner` on the first upgrade so Adam starts with the expanded parameter set. Later runs detect attention checkpoints automatically and support learner restoration. Existing runs keep their selected architecture.

After explicit matchup processing, both teams read their opponents simultaneously. Each direction learns a separate bias on the current defender-to-attacker links. Next each team attends to its own updated teammates, excluding the player itself. All four modules exclude padding and have independent projections with four heads of width eight. Their zero-initialized output projections preserve the original scores on upgrade. Attention runs once per state, shared across its candidate commands.

For a short isolated CPU check from Training, set `$q` to a compatible roles checkpoint and use a fresh output directory.

```powershell
python -B -u learn.py --config examples/race_to_11_5v5_config.json --architecture attention `
  --checkpoint $q --device cpu --output-dir artifacts/tests/attention-check --history-rate 0 `
  --randomize-setup --hybrid-reward --fast-training --torch-threads 4 --env-workers 4 `
  --steps 1000 --warmup 128 --batch-size 128 --update-every 30 --target-interval 33 `
  --learning-rate 5e-6 --gamma 0.999 --n-step 12 --td-mode poisson --td-max-steps 32 `
  --continuous-samples product --shot-clock-urgency --basket-relative --eval-games 0
```

## Device selection

Training defaults to `--device auto`. PyTorch uses CUDA when available and CPU otherwise. Select a GPU runtime in Colab before running the fixed notebook. Use `--device cuda` to fail early if CUDA is unavailable, or `--device cpu` for CPU-only runs. Check `device` and `gpu` in the gameplay manifest. The Kernel, replay storage and parallel evaluation workers stay on CPU. Small jobs can be faster on CPU.

## Candidate batches and timing

With `--continuous-samples product`, the sampler caches grid positions and applies
the original shuffled axes. It draws jitter from the same Python RNG in row order,
skipping trailing defaults. NumPy computes ranges and wrapped world angles in
float64. The simulator receives the same action dictionaries in the same order.

Candidates that vary only by continuous parameters share a prototype. Compact
rows hold a prototype index, distance, curvature, angle, basket bearing and court
sign. Missing parameters use NaN internally. Expansion writes zero and clears the
presence mask. Explicit zero retains its mask. CPU training expands with NumPy.
CUDA training stores compact next actions in host replay and expands decision and
replay batches on the device before scoring. Selected actions stay dense.
Fixed-count sampling keeps the original dense encoder.

The training log reports cumulative `timing.seconds` and `timing.share_pct` every
250 steps. Each `timing_XXXXXXX.json` covers training through that step before
saving the checkpoint. The final `summary.json` includes final evaluation and
weight saving. Installation, initial weight saving and GitHub uploads are excluded.

| Stage | Included work |
| --- | --- |
| generation | Legal actions, parameter sampling and deduplication |
| encoding | Focus filtering, observation features, packing or CPU expansion |
| simulation_wait | Step submission and blocking for Kernel results |
| reset | Submitting and waiting for new games |
| inference | Exploration, action selection and transfers |
| sampling | Replay draws |
| update | TD targets, forward and backward passes, and the optimizer |
| evaluation | Full evaluation rounds, including simulation and inference |
| checkpoint | Local saves of numbered and final weights |
| other | Replay insertion, reward processing, logging and remaining host work |

CUDA events measure `cuda_expansion_ms` within inference and updates. Exclude this
nested interval when summing wall times. Stage times include waits for device
results. Simulation that overlaps encoding does not count toward simulation wait.

## CPU throughput

`--fast-training` uses four trainer threads and enables sampled TD by default.
In the example above, each replay draw uses a positive Poisson horizon with
rate 14 (redraw zeros). Cap it at the available
commands before the episode boundary or training cutoff and at `--td-max-steps`
(default max(32, twice the rate)). The cap delays insertion until the window is full
or the episode ends. Overlapping windows reference the same raw transitions.

Each target uses the actual prefix's signed rewards, shaping, next candidates, terminal
flags and discount power. The dedicated RNG uses training seed + 14. `td_horizon_draws`
counts effective lengths, and `mean_td_steps` reports each batch mean. Rate 14 increases
the nominal mean from the old 10.1 and makes one-step draws very rare. Use rate 10
for a closer mean-matched comparison.

`--fast-training` or `--sample-td` defaults to Poisson when n > 1. Remove any old
`--one-step-weight` flag to enable that default. Explicit one-step weights retain
the previous mixture for reproducibility. Use `--td-mode legacy --sample-td --n-step 14
--one-step-weight 0.3` to reproduce the old sampler. Explicit Poisson mode rejects
mixed weights and `--no-sample-td`.

Grouped candidate scoring always reuses projections, including when loading older checkpoints. For `shared`, `roles` and `attention`, the Q head projects shared features once per state and actor and target features once per player before gathering candidates. The bias is added once. The network weights and input format stay unchanged.

With `--env-workers 4`, the trainer gathers each group of matches in slot order, draws exploration decisions in that order and scores the remaining decisions in one batch. The MLP projects each state once in its first linear layer. The shared model computes the player embeddings, team means, and game context once per state across all candidate actions. Both paths also apply to Double DQN target selection at both horizons. Floating-point rounding can change close action rankings and subsequent trajectories.

`--eval-workers` defaults to `--env-workers` and is capped at the number of evaluation games. Each evaluation process runs one Kernel match at a time with one PyTorch thread. The trainer reuses the pool at later checkpoints, waits for all games before updating weights and writes results in seed and seat order. Use `--eval-workers 1` for serial evaluation or lower memory use. Evaluation workers stay resident between checkpoints.

## Optional training potentials and mixed TD

Rebuild the Kernel before using the estimator. The following settings work independently and leave network inputs and evaluation rewards unchanged. Both potential weights and the one-step loss weight default to zero.

- `--position-potential 0.02 --position-decay-ft 20` gives the offense `0.02 * exp(-distance / 20)` for the ball handler, retaining the shooter while a shot is pending. The potential is zero behind the backboard or without a handler or pending shooter.
- `--shot-potential 0.02 --shot-neutral-points 0.9` gives the offense `0.02 * (expected_points - 0.9)` while a shot is pending. The estimate changes with the defense and clears on resolution. It equals the current make probability times two or three, excluding free throws and rebounds. The default threshold corresponds to 45% on twos and 30% on threes.
- `--include-shot-estimates` enables the Kernel's `include_shot_estimates` option independently. A positive shot weight enables it automatically. A pending shooter's `shot_estimate` reports shot difficulty, the shooting modifier, unblocked make probability, block probability, field goal probability, point value and expected points. The Kernel evaluates the current defense without rolling dice or predicting future commands.
- `--n-step 14 --one-step-weight 0.3` combines 30% one-step and 70% multi-step smooth L1 losses for each replay batch. Both horizons use their own signed Double DQN bootstrap. A weight of one uses only the short loss. Set `--n-step 1` for immediate replay insertion in a purely one-step run.
- With `--sample-td`, each replay row independently draws one horizon. The selected transition supplies the signed reward, shaping, actual discount length, next actions, side change and terminal flags. The batch mean estimates the same weighted loss with extra sampling variance. Counts in `td_horizon_draws` track the selected branches, including shorter multi-step tails at episode boundaries. Update logs report each branch's mean loss only when sampled. Target diagnostics use the chosen horizon. The horizon RNG is separate from exploration and replay sampling.

For each command the trainer adds `gamma * next_potential - current_potential` from the acting team's perspective. Both potentials reverse sign for the defense. They end at zero on game completion and timed match truncations. A training budget cutoff keeps the bootstrap state. A transient shot potential cancels within a multi-step return spanning both submission and resolution, so the short loss provides a separate learning signal.

Episode logs include `position_shaping_abs_sum` and `shot_shaping_abs_sum`, the sums of absolute per-command changes after discounting. Mixed updates log `one_step_loss` and `n_step_loss` separately. When computing both horizons for every row, the reported target mean and absolute TD error use the weighted target for diagnostics. Scoring replay still selects actual score changes only.

## Scoring and terminal replay

Use `--terminal-games-per-slot 4 --scoring-events-per-slot 16` to increase the reserved counts as experience accumulates. With both sample limits set to four, terminal replay unlocks one slot at 4, 8, 12 and 16 decisive games. Scoring replay unlocks one at 16, 32, 48 and 64 scoring events by either team. Counts start at zero for each training run and accumulate across workers. Ordinary replay fills unused slots and can sample these same experiences from the start. Each archive logs its current `quota`. Omitting either option keeps that archive's fixed quota.

For a batch of 64, use `--scoring-replay-samples 4 --scoring-replay-window 14 --terminal-replay-samples 4` to draw 56 ordinary, 4 scoring and 4 terminal examples when available. Scoring replay is disabled by default. Its separate buffer holds 4,096 examples by default (`--scoring-replay-capacity`).

Every score by either team selects the scoring command and up to 13 previous commands in that match, including scores in games that time out. Each selected example enters the archive once its usual TD return is ready. Overlapping windows share examples. The sampler picks terminal rows first, excludes duplicates across pools and fills any shortfall from ordinary replay.

In `metrics.jsonl` and `summary.json`, divide the top-level `nonzero_samples_drawn` by `samples_drawn` to measure the fraction of sampled returns with nonzero reward before bootstrapping. The nested `scoring_replay` and `terminal_replay` counts describe each reserved portion.

## Hybrid reward

Each point scored earns **+0.02** and each point conceded earns **−0.02**, including free throws. A win after `t` game seconds adds `1 + 2^(-t/150)`. The losing team receives the opposite adjustment. If neither team reaches 11 by the time or command limit, both keep their scoring rewards with zero outcome bonus. [Reward calculation](../rollout.py)

An 11–10 win at 300 seconds earns **+1.27**. A 10–0 lead at timeout earns **+0.20** and counts as a truncation.

## Check results

Use `--match-logs` to save a pair of files per game. Self-play uses `matches/training/`. Evaluation uses `matches/evaluation/before/`, `matches/evaluation/step_0020000/` and so on, ending in `matches/evaluation/after/`. Game numbers start at zero in each directory and match the episode number or evaluation array index. Use `learner_side` to select the evaluated team. In self-play both teams use the training policy.

- `game_000000.json` contains rosters, possessions started, action counts by role, scoring events, shot clock violations, shooting totals and individual shot results. Side arrays use A then B. Exclude `budget_cutoff` games when calculating completion rates. A missing summary can indicate an interrupted game.
- `game_000000.jsonl.gz` contains one JSON object per command. The first row includes the initial court. Each row includes the action and parameters, Kernel output and events, and the resulting court. Group by the **preceding** snapshot's `seconds` to inspect a round. Training rows also record the global step, epsilon and acting team's immediate rewards before and after shaping.

Shot results use the Kernel's shot resolution messages. Pending shots canceled before resolution are excluded. Attempts include blocks and shooting fouls, even on a miss. Free throws affect the score separately. Distance and any available shot estimate come from the observation just before resolution. Use `--include-shot-estimates` if the shot potential is off. The logs are for analysis and omit parts of the full game state.

Read a single game in Python from the run directory.

```python
import gzip
import json

with gzip.open('matches/evaluation/after/game_000000.jsonl.gz', 'rt', encoding='utf-8') as stream:
    for row in map(json.loads, stream):
        if 'resolved_shot' in row:
            print(row['step'], row['resolved_shot'])
```

Compare `evaluation_before.json`, each intermediate `evaluation_step_*.json`, and `evaluation_after.json` for wins, losses, truncations, and mean net score. Training pauses at each checkpoint to play a fixed random opponent on the same four seeds, swapping A/B seats for eight games. The final checkpoint is evaluated once. Set `--eval-games 0` to disable evaluation. `episode_return` includes scoring and the outcome bonus. `terminal_reward` records the bonus alone.

Use `metrics.jsonl` to follow training and `summary.json` to check completion. `manifest.json` records the run settings. The trainer saves weights every 20,000 steps and writes the final weights to `latest.pt`.

`nonzero_reward_transitions` counts commands with raw reward. `nonzero_training_reward_transitions` includes shaping. Divide `nonzero_replay_returns` by `replay_rows_added` for coverage of accumulated training rewards before bootstrapping. Discounting can produce small nonzero changes even at unchanged positions. Each example uses its starting team's perspective, including when a defender's `proceed` resolves a basket.
## Historical opponents

Seed once from the two experiments whose gameplay and roster hashes match the current rules.
From Training run:

```powershell
python -B opponents.py artifacts/learning/5v5-random-setup-027-roles artifacts/learning/5v5-random-setup-028-roles
```

Rank trained snapshots by mean episode return, then net score, on the shared paired
evaluation games. Skip duplicate weights and zero-update warmups. These are historical
scores against the random opponent. Older weights run in the current court frame.
The initial five frozen copies and SQLite ratings live outside individual experiments in
`artifacts/opponents`. Initialization refuses to overwrite a pool. To start another,
use `--pool PATH` for initialization and `--history-pool PATH` in learn.py.

With the default pool installed, fully featured 5v5 roles training samples a historical
game with probability 0.20 on every reset. Set `--history-rate 0` for pure self-play,
or specify a positive rate to require a compatible pool. Other configurations use
pure self-play unless you specify a pool or a positive rate. One randomly assigned seat uses frozen greedy
actions for the entire game. The learner keeps epsilon exploration and stores both
sides in acting-side replay. Evaluation still uses the fixed random opponent.

The pool uses the sampling rule from [OpenAI Five, equation 14](https://arxiv.org/pdf/1912.06680#page=59)
with a project-specific defeat coefficient of 0.2. Initial opponents start at zero
quality. Draw opponent i from softmax(q). On a learner win, subtract
`0.2 / (N p_i)` from its quality using the pool size and conditional probability
at draw time. The change applies only to future results. Historical
wins, ties, timeouts and budget cutoffs leave quality unchanged. Episode records save
the opponent, learner side, draw probability and outcome. The manifest and summary
record starting and ending distributions.

New opponents must achieve a mean net score of at least +4 against the fixed random
opponent across the full evaluation, including timeouts. This applies to seeding,
imports, regular checkpoints and final weights. Missing or disabled evaluations
prevent admission. Existing pool members retain their ratings. Qualifying distinct
trained checkpoints join at the current maximum quality. This uses the trainer's
checkpoint interval as the publication cadence. Warmup snapshots without updates
and identical weights are skipped. Each opponent file contains only online weights
and model metadata. On startup the trainer also imports completed older runs in the
same output parent that used this pool before automatic enrollment was introduced.

The local storage policy retires an opponent when its sampling probability falls
below 1% of the highest probability, equivalently when its quality trails the maximum
by more than ln(100). This threshold is a project choice. Checks run on pool open
and after learner wins. Only the pool copy is deleted. Original experiment checkpoints
remain intact. A retired weight digest prevents automatic re-entry. A game already
in progress keeps its own frozen model until it ends. Equally weighted opponents
are retained regardless of pool size, so there is no hard disk limit.
