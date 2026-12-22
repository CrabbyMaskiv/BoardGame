# Learned half-court setups

These optional CPU models evaluate normal 5v5 setups from the offense's perspective. Both heads are separate from the gameplay checkpoint. Training one head leaves the others frozen. The default gameplay command still uses fixed or randomized setups.

## Train and compare

Run from Training in PowerShell. Use a compatible frozen gameplay checkpoint and a new output directory. The example uses the teacher from run 027. To train one head through Codex, use `$boardgame-train-defense` or `$boardgame-train-offense`.

```powershell
dotnet build ../Kernel/BoardGame.csproj
if ($LASTEXITCODE -ne 0) { throw 'Kernel build failed' }
$q = 'artifacts/learning/5v5-random-setup-027-roles/step_0280000.pt'
$root = 'artifacts/setup/' + (Get-Date -Format 'yyyyMMdd-HHmmss')
python -B -u setup_train.py defense --q $q --out "$root/defense" --openings 2048 --variants 4 --games 4 --epochs 50 --seed 387100
if ($LASTEXITCODE -ne 0) { throw 'Defense training failed' }
python -B -u setup_train.py offense --defense "$root/defense" --out "$root/offense" --epochs 50 --seed 387100
if ($LASTEXITCODE -ne 0) { throw 'Offense training failed' }
python -B -u setup_train.py benchmark --q $q --defense "$root/defense" --offense "$root/offense" --out "$root/bench" --trials 128 --seed 630091
```

The trainer uses [the normal 5v5 configuration](../examples/race_to_11_5v5_config.json), randomized rosters and four CPU threads by default. For a quick check use `--openings 16 --variants 2 --games 0 --epochs 2`. Opening examples contain no fatigue or score variation. Increase `--games` to include more live possession starts. In the example the opening samples dominate, so validate on later possessions before relying on late-game behavior.

Each training directory contains `settings.json`, `examples.pt`, `best.pt` and `metrics.json`. Preserve the defense directory for offensive training. Every fifth group is reserved for validation. A group includes all variants of an opening or all placements in one game. Selection uses validation mean absolute error (MAE). The comparison baseline predicts the training mean. The benchmark checks the teacher hashes, uses a separate seed range and excludes a warmup trial from medians.

The frozen Q teacher now evaluates both baskets in the [same court frame](../README.md#tensor-layout). Defense checkpoints and metrics record `q_court_frame=offense_positive_x_v1` alongside the teacher hash. Older examples may have different labels even with identical Q weights. Generate a fresh defense directory and use that directory when distilling its offensive counterpart.

## What each head learns

When the teacher is an [attention Q-network](LEARNING.md#attention-and-checkpoint-upgrades), defense training copies the Q player encoder weights for ratings, stamina, imbalance, owned custom skills and buff counts and Streak Shooter stacks. Legacy teachers retain their original stack and timer projection. This gives the same embedding as zeroing all unavailable gameplay inputs. The offensive head inherits the same frozen weights from the defense checkpoint. Each head learns a separate 128-to-32 projection that adds the shared embedding to its local player representation. These version 2 setup checkpoints are self-contained. Earlier version 1 heads still load, and training from earlier gameplay architectures retains the original setup model.

- **Defense.** The Kernel applies a legal formation, assigns the handler, then reports actual skill availability and legal targets. The frozen Q teacher scores the sampled opening commands. The largest Q is the label. Use `--samples` to vary continuous candidate sampling. The learner sees roster ratings, owned custom skills, buffs, stamina, imbalance, team scores, clock, positions, handler and assignments. It never receives post-placement skill feasibility. Sampled defenses include individual coverage, repeated assignments and concentrated coverage.
- **Offense.** The frozen defense head ranks all 3,125 assignments for each offensive example. The trainer refines the best `--top 16` with `--steps 4` projected gradient steps and uses the lowest predicted value found as the label. The offensive head sees both rosters, global context, handler and offensive positions only. No sign flip is needed.
- **Search.** Both networks share weights across players within each head. Geometry includes distances to the rim, spacing and, for defense, assignment offsets, nearby pressure and coverage counts. A grid provides mutually clear initial defensive positions for every assignment. Gradient updates use continuous coordinates, clamp court bounds, backtrack on collisions and retain the best legal iterate. The shortlist is approximate. Set `--top 3125` to refine all assignments at higher cost.

## Use in gameplay

Add these flags to an existing 5v5 `learn.py` command for frozen setup policies on both teams during self-play and evaluation. Gameplay updates still affect only the Q-network.

| Flags | Behavior |
|---|---|
| `--setup-defense "$root/defense/best.pt"` | Select a random offensive start and optimize the defense. |
| Above plus `--setup-rounds 1` | Compare all five handlers, take a joint offensive ascent step against each fixed reply, then search for defensive responses again. |
| Defense plus `--setup-offense "$root/offense/best.pt"` | Optimize all five handler hypotheses with the distilled offense head, then run defensive search once for the winning hypothesis. |
| Both heads plus `--setup-rounds N` | Start from offensive proposals and perform N alternating rounds. |

The setup policy is independent of which team controls subsequent gameplay. In evaluation the random opponent still plays random commands. Keep setup flags consistent across comparisons. `--randomize-setup` still shuffles rosters when a learned policy supplies positions.

The [bridge](BRIDGE.md) requests a complete formation during each normal setup. Coordinates are in feet with the offense attacking toward positive X. The Kernel rotates both axes for Team B. The handler has x = 0, all other players have 0 < x ≤ 46, absolute y ≤ 25 and every pair must be more than three feet apart. The wire object contains a zero-based `handler` index, two arrays of coordinate pairs (`offense` and `defense`), and one zero-based attacker index per defender in `matchups`. Duplicate assignments are legal. Placement consumes no gameplay commands, seconds or action points. Fast breaks keep their existing positions and use the fixed transition assignments.

## Interpret efficiency

The benchmark times defense against a fixed offense, alternating search, the two-head shortcut and a separate Kernel plus Q verification. Compare `defended` with `baseline` for the same offense. Compare `distilled` with `alternating` for the same five starting hypotheses. Lower values favor defense. These scores estimate the best sampled legal opening action. They do not measure win rate. Add `--possessions 24` to play the first 24 paired openings per method until possession changes or the match ends. The two teams play greedily using the same frozen Q-network. The extra gameplay time is reported separately.
