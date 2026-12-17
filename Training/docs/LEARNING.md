# 5v5 Double DQN training

Both teams share one Q-network during self-play. Each game randomizes the rosters, starting positions, and defensive matchups. The first team to reach 11 points wins. Games end after 300 game seconds or 6,000 commands. [Match settings](../examples/race_to_11_5v5_config.json)

## Run training

Run this in PowerShell from the `Training` directory with [the neural network dependencies](../requirements-neural.txt) installed. Build the Kernel before the first run and after changing its code.

```powershell
dotnet build ../Kernel/BoardGame.csproj

$run = Get-Date -Format 'yyyyMMdd-HHmmss'
python -u learn.py `
  --config examples/race_to_11_5v5_config.json `
  --checkpoint artifacts/learning/5v5-random-setup-002-timeout-pace/latest.pt `
  --output-dir "artifacts/learning/5v5-hybrid-$run" `
  --randomize-setup --hybrid-reward --gamma 1 --n-step 14 `
  --steps 120000 --seed 20263111 `
  --epsilon-start 1.0 --epsilon-end 0.2 --epsilon-decay-steps 120000 `
  --env-workers 4 --torch-threads 1 `
  --checkpoint-every 20000 --eval-games 8
```

- `--steps` counts accepted commands across all games on all four workers. A defensive `proceed` advances the game clock by one second.
- The neural candidate generator and random opponent sample directions uniformly over a full turn, including headings near zero. Distance and curvature retain their 10% safety margins. Use the new run's initial evaluation as the baseline when comparing checkpoints trained before this change.
- `--shot-clock-urgency` adds `1 / (shot_clock + 1)` alongside the existing linear shot clock. When upgrading a checkpoint, the trainer initializes only the new input weights to zero. Subsequent loads detect the feature automatically.
- `--basket-relative` appends ten distances to the basket under attack, in the existing player order, divided by 92 feet. It adds the sine and cosine of the explicit action angle minus the actor’s bearing to that basket. Missing players, omitted angles and undefined bearings use zeros. Sampling and Kernel commands still use world angles. Upgrading a checkpoint preserves existing weights and initializes the 12 new input columns to zero. Later loads detect these features automatically.
- `--gamma` discounts training returns per command within one match, including both teams' actions. The hybrid default is 1. To compare with run 009, change only `--gamma 1` to `--gamma 0.999` and use a fresh output directory. A reward 1,000 commands away then retains about 37% of its value. Evaluation reports undiscounted returns for comparison across runs.
- `--n-step 14` counts commands within one match. Each side can issue six actions and one `proceed`, so a shot can receive its result in the same TD target even when both sides use the full allowance. Use `--n-step 1` for a one-step comparison. Hybrid training defaults to 14 and other modes default to 1.
- `--checkpoint` loads weights and starts a fresh optimizer, replay buffer, and exploration schedule. Omit this line to train from scratch.
- `--output-dir` must be new. The timestamp gives each run its own directory.

## CPU throughput

With `--env-workers 4`, the trainer gathers each group of matches in slot order, draws exploration decisions in that order and scores the remaining decisions in one batch. The first linear layer projects each state once and adds the projection of each candidate action. This also accelerates Double DQN target selection at both horizons. Existing checkpoints load without conversion. Floating-point rounding can change close action rankings and subsequent trajectories.

`--eval-workers` defaults to `--env-workers` and is capped at the number of evaluation games. Each evaluation process runs one Kernel match at a time with one PyTorch thread. The trainer reuses the pool at later checkpoints, waits for all games before updating weights and writes results in seed and seat order. Use `--eval-workers 1` for serial evaluation or lower memory use. Evaluation workers stay resident between checkpoints.

## Optional training potentials and mixed TD

Rebuild the Kernel before using the estimator. The following settings work independently and leave network inputs and evaluation rewards unchanged. Both potential weights and the one-step loss weight default to zero.

- `--position-potential 0.02 --position-decay-ft 20` gives the offense `0.02 * exp(-distance / 20)` for the ball handler, retaining the shooter while a shot is pending. The potential is zero behind the backboard or without a handler or pending shooter.
- `--shot-potential 0.02 --shot-neutral-points 0.9` gives the offense `0.02 * (expected_points - 0.9)` while a shot is pending. The estimate changes with the defense and clears on resolution. It equals the current make probability times two or three, excluding free throws and rebounds. The default threshold corresponds to 45% on twos and 30% on threes.
- `--include-shot-estimates` enables the Kernel's `include_shot_estimates` option independently. A positive shot weight enables it automatically. A pending shooter's `shot_estimate` reports shot difficulty, the shooting modifier, unblocked make probability, block probability, field goal probability, point value and expected points. The Kernel evaluates the current defense without rolling dice or predicting future commands.
- `--n-step 14 --one-step-weight 0.3` combines 30% one-step and 70% multi-step smooth L1 losses for each replay batch. Both horizons use their own signed Double DQN bootstrap. A weight of one uses only the short loss. Set `--n-step 1` for immediate replay insertion in a purely one-step run.

For each command the trainer adds `gamma * next_potential - current_potential` from the acting team's perspective. Both potentials reverse sign for the defense. They end at zero on game completion and timed match truncations. A training budget cutoff keeps the bootstrap state. A transient shot potential cancels within a multi-step return spanning both submission and resolution, so the short loss provides a separate learning signal.

Episode logs include `position_shaping_abs_sum` and `shot_shaping_abs_sum`, the sums of absolute per-command changes after discounting. Mixed updates log `one_step_loss` and `n_step_loss` separately. The reported target mean and absolute TD error use the weighted target for diagnostics. Scoring replay still selects actual score changes only.

## Scoring and terminal replay

Use `--terminal-games-per-slot 4 --scoring-events-per-slot 16` to increase the reserved counts as experience accumulates. With both sample limits set to four, terminal replay unlocks one slot at 4, 8, 12 and 16 decisive games. Scoring replay unlocks one at 16, 32, 48 and 64 scoring events by either team. Counts start at zero for each training run and accumulate across workers. Ordinary replay fills unused slots and can sample these same experiences from the start. Each archive logs its current `quota`. Omitting either option keeps that archive's fixed quota.

For a batch of 64, use `--scoring-replay-samples 4 --scoring-replay-window 14 --terminal-replay-samples 4` to draw 56 ordinary, 4 scoring and 4 terminal examples when available. Scoring replay is disabled by default. Its separate buffer holds 4,096 examples by default (`--scoring-replay-capacity`).

Every score by either team selects the scoring command and up to 13 previous commands in that match, including scores in games that time out. Each selected example enters the archive once its usual TD return is ready. Overlapping windows share examples. The sampler picks terminal rows first, excludes duplicates across pools and fills any shortfall from ordinary replay.

In `metrics.jsonl` and `summary.json`, divide the top-level `nonzero_samples_drawn` by `samples_drawn` to measure the fraction of sampled returns with nonzero reward before bootstrapping. The nested `scoring_replay` and `terminal_replay` counts describe each reserved portion.

## Hybrid reward

Each point scored earns **+0.02** and each point conceded earns **−0.02**, including free throws. A win after `t` game seconds adds `1 + 2^(-t/150)`. The losing team receives the opposite adjustment. If neither team reaches 11 by the time or command limit, both keep their scoring rewards with zero outcome bonus. [Reward calculation](../rollout.py)

An 11–10 win at 300 seconds earns **+1.27**. A 10–0 lead at timeout earns **+0.20** and counts as a truncation.

## Check results

Compare `evaluation_before.json`, each intermediate `evaluation_step_*.json`, and `evaluation_after.json` for wins, losses, truncations, and mean net score. Training pauses at each checkpoint to play a fixed random opponent on the same four seeds, swapping A/B seats for eight games. The final checkpoint is evaluated once. Set `--eval-games 0` to disable evaluation. `episode_return` includes scoring and the outcome bonus. `terminal_reward` records the bonus alone.

Use `metrics.jsonl` to follow training and `summary.json` to check completion. `manifest.json` records the run settings. The trainer saves weights every 20,000 steps and writes the final weights to `latest.pt`.

`nonzero_reward_transitions` counts commands with raw reward. `nonzero_training_reward_transitions` includes shaping. Divide `nonzero_replay_returns` by `replay_rows_added` for coverage of accumulated training rewards before bootstrapping. Discounting can produce small nonzero changes even at unchanged positions. Each example uses its starting team's perspective, including when a defender's `proceed` resolves a basket.
