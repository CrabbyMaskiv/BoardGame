# Q-network training

Training now submits team foci with [`proceed`](PROCEED_FOCUS.md). The two earlier experiments used 79-feature actions. Their checkpoints cannot load directly into the new model.

`learn.py` updates parameters. `train.py` collects trajectories for replay with fixed weights or a random policy. Both use the same `model.py`, encoder, candidate generator, and Kernel environment.

## Default task — first to 11 in 300 seconds

`examples/race_to_11_config.json` sets the target score, game time limit, win reward half-life, and per-game command cap. Each defensive `proceed` resolution adds one game second. A possession change resets the shot clock while game time continues. The first team to reach at least 11 points within 300 seconds wins. A basket that reaches the target at the time limit takes precedence.

The winner receives `exp(-a*t)` and the loser receives its negative. By default, ongoing and truncated games give both sides zero. The default half-life is 150 seconds, so `a = ln(2)/150 ≈ 0.004621` per second. A 6,000-command cap prevents endless loops with no elapsed game time. Time and command truncations have a default TD target of zero and `gamma=1`. If the overall training budget expires midgame, the final transition retains a continuation estimate.

With `learn.py --timeout-score-pace-reward`, a time-limit truncation also yields a reward if the scores differ. For a leader with score `x`, target `S`, and elapsed time `T`, estimate the finish time as `t = T*S/x`. The leader receives `exp(-a*t)` and the opponent its negative. Ties and command-limit truncations still yield zero. The time-limit TD update uses only the immediate reward. Evaluation counts only target-score finishes as wins or losses and logs timeout rewards in `terminal_reward`. `nonzero_reward_transitions` includes rewarded timeouts. Use the same reward rules for comparisons because this flag changes the objective. The legacy `pretrain.py collect` format requires zero timeout returns.

By default, `max_actions_per_phase` allows six regular commands per offensive or defensive phase across the acting team during training and evaluation. Free actions such as `screen` count. At the cap, only `proceed` remains available. Defenders can still submit `defense_foci` with it. The count resets each phase.

The default model adds elapsed time, remaining time, remaining commands, and remaining actions this phase, giving 2,788 state and 104 action features. For compatible older 2,787-state models, `learn.py --checkpoint` adds a zero-weight column and preserves other weights. Replay these rules with `train.py --config examples/race_to_11_config.json`. Training and evaluation log `forced_proceeds` after action exhaustion, scores, game time, and ending reasons.

`--env-workers 4` advances up to four independent games in parallel. All transitions enter one replay buffer for one Q-network. `--steps` counts environment steps across all games. `--torch-threads` controls PyTorch CPU threads. Benchmark `--env-workers 4 --torch-threads 1` first. The main process still handles candidate encoding, optimization, and held-out evaluation sequentially. Record concurrency because it affects replay insertion order.

`learn.py --randomize-setup` uses the game seed to pool both rosters and redistribute players without replacement while preserving team sizes. Supply distinct player configurations across both teams. At tip-off and subsequent normal setups, randomize the initial handler near midcourt, perturb offensive positions, assign random matchups, and position defenders near their assignments. Fast breaks preserve positions and the handler while reshuffling matchups. Dice, team allocation, and positioning use independent random streams. Paired held-out games use the same seed and rosters with A/B swapped. Before and after evaluations share held-out conditions. Logs and evaluation files record the actual rosters. Run `dotnet build` in Kernel first.

### Optional score shaping

For timed games with a win reward and `gamma=1`, `learn.py --score-shaping 0.02` adds `0.02 * (next_margin - margin)` to the immediate reward used by Double DQN. Both margins use the team acting before the command. For example, when a defensive `proceed` resolves a two-point basket for the offense, the defending team gets −0.04 on that step if play continues.

At any game ending, including a clock or command limit, the next potential is zero. The final adjustment therefore subtracts the potential of the pre-command score. From either team's fixed perspective, adjustments sum to zero over a game starting at 0–0. A training budget cutoff midgame keeps the next potential and the continuation estimate.

The default scale is zero. `nonzero_training_reward_transitions` counts nonzero immediate rewards after shaping. `nonzero_reward_transitions`, `reward_a_sum`, and evaluation scores and rewards use the original environment values.

### Hybrid scoring and winning

Use `--hybrid-reward` for timed matches with `gamma=1`. The [hybrid_reward procedure](../rollout.py) pays 0.02 per point scored and deducts 0.02 per point conceded, including free throws and the final basket. A defensive command resolving an opponent's three-pointer receives −0.06 before any outcome bonus. Team A's cumulative reward is the negative of team B's.

Reaching the target at time `t` adds `1 + 2^(-t / half_life)` for the winner and subtracts it for the loser. Clock and command limits keep accumulated point rewards with zero outcome bonus. In the 300-second race to 11 with a 150-second half-life, an 11–10 win at the buzzer yields 1.27 and a 10–0 timeout yields 0.20. A tie yields zero. This ranks every win above every timeout for these rules. A risky play can still have a lower expected return than protecting a lead.

Hybrid runs record the combined objective in `reward_a_sum` and both nonzero reward counters. Evaluation reports the outcome bonus in `terminal_reward` and the full return in `episode_return`. For comparisons across schemes, use wins, losses, truncations, time to win, and net score. Each scheme uses a different return scale.

Run these PowerShell commands from the Training directory. Each run uses the same starting weights, four workers, training seed and eight paired-seat evaluation games. The first reproduces the earlier shaping experiment with projected timeout rewards. The second uses the hybrid objective. To compare shaping alone against the hybrid under identical timeout rules, omit `--timeout-score-pace-reward` from the first command. Each run needs a fresh output directory.

```powershell
$common = @(
    '--config', 'examples/race_to_11_5v5_config.json',
    '--checkpoint', 'artifacts/learning/5v5-random-setup-002-timeout-pace/latest.pt',
    '--randomize-setup', '--gamma', '1', '--steps', '120000', '--seed', '20263111',
    '--epsilon-start', '1', '--epsilon-end', '0.7', '--epsilon-decay-steps', '120000',
    '--checkpoint-every', '20000', '--eval-games', '8', '--env-workers', '4',
    '--torch-threads', '1', '--terminal-replay-samples', '0'
)
python -u learn.py @common --score-shaping 0.02 --timeout-score-pace-reward --output-dir artifacts/learning/5v5-random-setup-007-pbrs
python -u learn.py @common --hybrid-reward --output-dir artifacts/learning/5v5-random-setup-008-hybrid
```

## Net-score baseline rewards and targets

For each accepted and executed command, compute rewards in fixed A/B order.

```text
r_A = (A_after - A_before) - (B_after - B_before)
r_B = -r_A
```

A two-pointer gives +2/−2 and a three-pointer +3/−3. Free throws use actual points. There are no bonuses for passes, moves, steals, shot attempts, game outcomes, or command counts. Net points remain unclipped. Each step checks Kernel rewards against the score change.

Q(s,a) estimates expected discounted net points for the acting team after its action. Both sides share one network. If a defensive `proceed` resolves a basket for the offense, the defender's sample receives a negative reward.

The one-step Double DQN target uses the following equations.

```text
a* = argmax_{a in sampled_legal_candidates(s')} Q_online(s',a)
sign = +1 if the same team acts next, otherwise -1
y = r                          if terminated
y = r + gamma * sign * Q_target(s',a*) otherwise
loss = mean Huber(Q_online(s,a), stop_gradient(y))
```

The sign follows the decision maker, regardless of possession or offensive role. One team may issue several consecutive commands. The online network chooses the next action and the target network evaluates it to reduce overestimation from maximizing noisy values.

A true `target_score` finish has no bootstrap. In this baseline, `max_steps` truncation and overall budget exhaustion both retain the final state's bootstrap without counting as losses. After truncation, `observation.decision_side` is `null`. Encode using `state.current_turn_side` and the retained legal templates. Never send another action to an ended environment.

## Initial experiment

`examples/net_score_config.json` pits Curry and Klay against LeBron and Kyrie in 2v2. Swap A and B every game. Use fixed normal positioning, first to 11, and at most 1,000 commands per game. Keep the target fixed across experiments because this encoding omits `target_score`.

| Parameter | Default |
|---|---:|
| Collection steps | 12,000 |
| gamma | 0.99 per command |
| Optimizer | Adam with learning rate 0.0001 |
| batch size | 64 |
| Replay capacity | 10,000 with uniform sampling |
| Warmup | 512 transitions |
| Update frequency | Every 4 environment commands |
| Hard target sync | Every 250 gradient updates |
| Gradient norm cap | 10 |
| Exploration rate | Linear decay from 1.0 to 0.1 over 10,000 steps |
| Continuous candidates | 4 samples per discrete parameter combination |
| Checkpoints | Every 2,000 steps and at completion |
| Device | CPU with one PyTorch thread |

The original network used 2,784 state + 79 action features → 256/ReLU → 128/ReLU → 1, with 766,209 parameters. Huber loss limits the effect of large TD errors. Nonfinite losses, Q-values, or gradients stop training before invalid samples are written.

A per-command discount of 0.99 has an effective horizon of about 100 commands. Game time may differ considerably. Multi-action plays incur repeated discounts. Studying game-time discounting would require corresponding changes to TD targets and the definitions of state and time.

## Actions, exploration, and replay

Enumerate discrete actions and targets. Keep distance, heading, and curvature continuous. Sample a finite batch per state without a movement grid. `policy.py` samples the interior 10%–90% of each interval and includes default choices with trailing optional parameters omitted. This approximates the continuous maximum.

Explore with probability ε. During exploration, choose `proceed` 30% of the time and otherwise draw uniformly from all candidates. Outside exploration, choose the highest Q. This bias affects exploration only. Remove basic focus actions that repeat the current setting while retaining tactics with delayed effects. Alternating foci can still loop. Monitor truncation rates and action counts.

Each replay sample stores encoded `state/action/reward/next_state`, encoded legal candidates for the next state, `same_side`, `terminated`, and `truncated`. Sampling and caching candidates during collection avoids repeated parsing. The TD maximum covers only this legal subset and may miss better continuous parameters.

Both teams use the same online network for ε-greedy self-play and contribute to replay. The target network and replay aid stability without guaranteeing convergence or preventing forgetting. Ordinary replay samples uniformly by default.

### Optional terminal replay

With the default `--batch-size 64`, `--terminal-replay-samples 4` selects **60 ordinary samples and 4 terminal-buffer samples**. Each concurrent game retains its last 32 environment transitions independently. Only reaching the target score archives this window. Timeouts, command caps, and training budget cutoffs still feed ordinary replay only. Adjust the window with `--terminal-replay-window` and capacity with `--terminal-replay-capacity` (default 4,096 transitions, oldest evicted first).

Sample uniformly within each buffer and use each transition at most once per batch. Ordinary replay fills shortages. Terminal windows include both teams' original actions, including the final defensive `proceed` and earlier shots or movement. Only the actual terminal transition receives the direct outcome reward. Earlier values propagate by one-step TD. Fixed event quotas deliberately change sample weights and can change the learned policy. Evaluation rules, rewards, and action selection remain unchanged. Both buffers live in memory for one run. `--checkpoint` warm-starts weights only.

Progress and summaries report `terminal_replay` with current `size`, cumulative `archived_episodes`, total `samples_drawn`, and `nonzero_samples_drawn` for samples carrying nonzero immediate rewards. Top-level `nonzero_reward_transitions` counts new rewarded transitions in the environment. Repeated sampling leaves this count unchanged.

### Pretraining Q with full-game Monte Carlo returns

Before resuming Double DQN, collect full self-play games with frozen `5v5-003-control/latest.pt` weights and start fitting observed returns from the same weights. Use the 5v5 race to 11 in 300 seconds, swap A/B rosters each game, and use `epsilon=0.1` by default for diversity. Keep every decisive game and independently retain about 25% of timeouts. Each compressed game file stores stepwise state vectors, executed action vectors, acting sides, and both terminal rewards. Reuse the dataset across fitting experiments.

With zero intermediate rewards and `gamma=1`, each target is `G_t = terminal_rewards[acting_side_t]`. For a win at 150 seconds, every action taken by the winner receives +0.5 and every action by the loser −0.5. Both sides receive zero on timeout. Identify the actor from the pre-action state. Returns reflect subsequent actions, opponents, and selection of decisive games under the collection policy. Use these estimates for initialization and test action quality on fresh seeds.

`fit` splits training and validation by whole game and fits `Q(s,a)` with Huber loss. `summary.json` records validation errors before and after fitting, the split, and selected epoch. `latest.pt` holds the lowest-validation-loss epoch and works with `learn.py --checkpoint`. Run both commands in Training with separate new output directories.

```powershell
python -u pretrain.py collect --config examples/race_to_11_5v5_config.json --checkpoint artifacts/learning/race-to-11-5v5-003-control/latest.pt --output-dir artifacts/pretrain/5v5-mc-data-001 --games 80 --seed 20261511 --epsilon 0.1 --keep-timeout 0.25
python -u pretrain.py fit --dataset artifacts/pretrain/5v5-mc-data-001 --checkpoint artifacts/learning/race-to-11-5v5-003-control/latest.pt --output-dir artifacts/pretrain/5v5-mc-fit-001 --epochs 5 --batch-size 256 --learning-rate 0.00003 --validation-fraction 0.2
```

Collection also writes `matches.jsonl` and `balance.json` by default. Each match row includes seed, A/B roster mapping and names, opening possession, score, ending reason, scoring events, offensive and defensive action counts, and forced advances. Balance statistics group by roster, seat, and their combination. They include wins, losses, timeouts, margins, and points for and against per 100 seconds and per possession started. Roster IDs follow `rosters` order. Seats 0 and 1 mean A and B. Count the opening possession and all possessions actually started, including unfinished possessions at timeout. Exclude any next possession initialized during the terminal command.

Add `--log-steps` to `pretrain.py collect` to write `match_steps.jsonl` with action parameters, scores and positions before and after, possession, clocks, engine events, and text logs. Balance statistics and step logs include every game, even discarded timeouts. Offensive action counts measure command selections. Inspect step logs for resolved shots. These statistics describe the collection policy and settings used.

See Sutton and Barto (2018), chapter 5, [Monte Carlo Methods](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf#page=127). [Deep Q-learning from Demonstrations](https://arxiv.org/abs/1704.03732) also uses collected data to improve initial performance. This entry point performs supervised regression on observed returns only.

### Methods and references

| Method | Application in this project | Original or related research |
|---|---|---|
| Temporal differences (TD) and Q-learning | Update `Q(s,a)` from one observed transition and estimate future return from next-state candidates. Tabular convergence conditions do not transfer directly to the neural network and finite candidate set. | Sutton (1988), [Learning to Predict by the Methods of Temporal Differences](https://doi.org/10.1007/BF00115009), Watkins & Dayan (1992), [Q-learning](https://doi.org/10.1007/BF00992698) |
| Experience replay and DQN | Approximate Q with a neural network, batch past experience, and periodically sync a separate target network. Train with ε-greedy exploration and evaluate with the best sampled Q. Extra `proceed` probability is a project choice. | Lin (1992), [Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching](https://doi.org/10.1007/BF00992699), Mnih et al. (2015), [Human-level Control through Deep Reinforcement Learning](https://www.nature.com/articles/nature14236) |
| Double DQN | The online network selects the next action and the target network values it to reduce maximization bias. | van Hasselt, Guez & Silver (2016), [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461) |
| Zero-sum Markov games and self-play | One network plays both sides from the actor's perspective. Preserve the future value sign for the same team and reverse it for a switch. The model uses no tree search. Silver et al. provide a related self-play example. | Littman (1994), [Markov Games as a Framework for Multi-Agent Reinforcement Learning](https://aima.eecs.berkeley.edu/~russell/classes/cs294/f21/papers/Littman_ICML94_Markov_Games.pdf), Silver et al. (2017), [Mastering the Game of Go without Human Knowledge](https://www.nature.com/articles/nature24270) |
| Parameterized actions | Choose players, skills, and targets discretely. Sample legal continuous distances and headings and score them with `Q(s,a)`. This approximates maximization with simpler sampling than QT-Opt's stochastic optimization. | Hausknecht & Stone, [Deep Reinforcement Learning in Parameterized Action Space](https://arxiv.org/abs/1511.04143), Kalashnikov et al. (2018), [QT-Opt](https://proceedings.mlr.press/v87/kalashnikov18a.html) |
| Finite horizons and truncation | Remaining game time enters the state and a game timeout ends continuation value. The training budget only stops collection. The 11-point target, 150-second half-life, and six-action cap are project settings. | Pardo et al. (2018), [Time Limits in Reinforcement Learning](https://proceedings.mlr.press/v80/pardo18a.html) |
| MLP and ReLU | Concatenate fixed-length state and action vectors. Two fully connected ReLU layers produce features for a scalar Q output. Rules determine slots, relationships, and masks. | Nair & Hinton (2010), [Rectified Linear Units Improve Restricted Boltzmann Machines](https://icml.cc/2010/papers/432.pdf) |
| Adam and Huber loss | Update weights with Adam, use Smooth L1 (equivalent to Huber at `beta=1`) for TD loss, and cap the gradient norm. | Kingma & Ba (2015), [Adam](https://arxiv.org/abs/1412.6980), Huber (1964), [Robust Estimation of a Location Parameter](https://doi.org/10.1214/aoms/1177703732) |
| Event stratification and terminal replay | Archive windows preceding the target score and allocate a fixed batch quota. Event Tables is the closest reference. This implementation omits dynamic TD-error weighting, importance sampling correction, and multistep returns. | Kompella et al., [Event Tables for Efficient Experience Replay](https://arxiv.org/abs/2211.00576), Schaul et al. (2016), [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952), Brittain et al., [Prioritized Sequence Experience Replay](https://arxiv.org/abs/1905.12726) |
| Parallel collection | Several independent engine processes advance synchronously for one learner. Horgan et al. describe related distributed collection with asynchronous prioritized replay, which this project omits. | Horgan et al. (2018), [Distributed Prioritized Experience Replay](https://arxiv.org/abs/1803.00933) |

## Running experiments

Run `dotnet build` in Kernel first, then run this command in Training.

```powershell
python learn.py --config examples/net_score_config.json --output-dir artifacts/learning/net-score-001
```

Choose a new output directory to protect earlier experiments. For a small smoke test, run

```powershell
python learn.py --config examples/net_score_config.json --output-dir artifacts/learning/smoke --steps 100 --warmup 16 --batch-size 8 --eval-games 0
```

`--checkpoint .../latest.pt` warm-starts weights with fresh replay, optimizer, and exploration progress. Checkpoints also store target and optimizer states for future use. The original implementation cannot restore them and omits replay. Inference remains compatible with `model.load_model` and `train.py --checkpoint`.

## Outputs and evaluation

- `manifest.json` records all arguments, rosters, reward definitions, vocabulary fingerprint, SHA256 hashes of source files, player files and the actual DLL, and runtime versions.
- `initial.pt`, `step_XXXXXXX.pt`, and `latest.pt` hold model and training state. Completed temporary files replace their destinations. Earlier experiment directories remain intact.
- `metrics.jsonl` records loss, mean Q, target, absolute TD error, and gradient norm per update, progress every 250 steps, and each game's scores, action counts, and termination, truncation, or budget flags.
- `summary.json` records completion status, steps, optimization count, scoring transitions, and the latest update metrics.
- `evaluation_before.json` and `evaluation_after.json` use identical held-out seeds and random baseline opponents without gradient updates. The default is four games in pairs with swapped rosters and A/B positions, capped at 400 steps each. Only true finishes count as wins or losses. Report truncations separately and net points across all games.

Self-play rewards sum to zero across teams, so their sum cannot measure progress. Four evaluation games offer only an initial indication. A lead at truncation does not count as a win. Stronger conclusions require longer evaluations, more seeds, and fixed historical opponents.

The first experiment checks the training pipeline and signal. Verify scoring, gradient updates, and weight changes before comparing against independent opponents. Hidden conditional buff state and limited candidate search constrain learning. Extra rewards could obscure these limitations.

## Verification

```powershell
python -m unittest -v tests.test_learning
python -m unittest discover -s tests -v
```

Tests cover TD signs across team changes and consecutive actions, termination and truncation, online selection and target evaluation, target freezing and synchronization, real gradient updates, replay replacement, exclusion of ineffective focus actions, live Kernel training, checkpoint compatibility, and the total step budget.

## First run on 2026-11-21

Run `artifacts/learning/net-score-20261121-001/` collected 12,000 steps and performed 2,873 gradient updates across 13 episodes. One reached the target score, 11 reached the environment step cap, and the last ended at the training budget. Seventeen transitions had nonzero rewards and teams scored 47 points in total. Compared with initialization, 116,095 parameter elements changed. All weights remained finite.

All four evaluation games both before and after training ended 0–0 at the 400-step cap. These results establish no improvement in win rate or net points. Training used 2,999 focus actions. Filtering repeated settings still allowed alternating switches. Only about 0.14% of transitions carried nonzero rewards. The run demonstrated working collection and optimization, with no evidence yet of effective basketball play. Compare exploration, loop handling, and candidate quality separately in the next round while retaining the net-score reward.
