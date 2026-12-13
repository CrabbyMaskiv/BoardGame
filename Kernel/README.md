# Basketball board game debugger

The engine lives in `src/` and the standalone verification project in `tests/`. See the [rulebook](docs/Rulebook.md) and [directory guide](docs/STRUCTURE.md).

## Build and run

Install the [.NET SDK](https://dotnet.microsoft.com/download) (8.0 or later). From `Kernel`, run

```powershell
dotnet build
dotnet run
```

`./build.ps1` also runs `dotnet build`. The game no longer includes the test code or the old `dotnet run -- verify` command. Run the [test project](tests/README.md) separately.

```powershell
dotnet run --project tests/BoardGame.Tests.csproj
```

## Training

Build the engine first, then call Python's `GameEnvironment` from `Training`. The command `dotnet bin/Debug/net8.0-windows/BoardGame.dll train` exchanges one JSON object per line over standard input and output. Logs go to standard error. A normal launch starts `ConsoleCommandLoop`.

Both modes use `CommandDispatcher` for commands and `RosterLoader` for players. Training uses `SnapshotWriter` to serialize states and action templates in memory. It opens no window and writes no per-step snapshots. See the [training bridge](../Training/docs/BRIDGE.md) for configuration, examples, and limitations.

Standard and custom passes store the pending skill instance in `Player.PendingPass`. Snapshots and turn resolution use that instance so skills such as Pocket Pass retain their intended receiver.

## Reproducible dice rolls

Run `dotnet run -- --seed 12345` to seed the dice before initialization, including the opening tip. Omit the flag for normal randomness. In code, call `DiceManager.Instance.SetSeed(12345)`. Repeating the seed restarts the sequence. `DiceManager.Instance.SetSeed(null)` restores normal randomness. `Roll`, `Roll1D20`, and `Roll2D6` share one stream.

A seed alone cannot restore a game. Reproduction requires the same rules, runtime version, initial configuration, and order of rolls. During training, seed once before each game and record the seed and actions. Reseeding each step would restart the stream. Run parallel games in separate processes because the dice manager is a process-wide singleton.

## Playing from the console

Enter the number of players per team and a configuration path, or press Enter for the default roster. See `Config/player_debug.json` for an example. The first possession uses a half-court setup. Each subsequent possession offers a half-court offense (16 seconds) or fast break (24 seconds).

### Commands

Indices refer to players on the acting team unless indicated otherwise. Angles are in radians.

| Command | Effect |
| --- | --- |
| `move <i> <dist> [r] [angle]` | Move player i. `move 0 5` follows the current heading and requires a speed marker. `move 1 3 0 0` goes 3 units straight right. `move 2 4 0.5 0` starts right and follows an arc of curvature 0.5 for 4 units. |
| `accelerate <i> <angle>` | Set `speedUpMarker`. Try `accelerate 0 0` to accelerate right. |
| `changedirection <i> <angle>` | Turn player i. Use `changedirection 0 1.57` to turn upward. |
| `stop <i>` | Stop a player who has a speed marker, e.g. `stop 0`. |
| `screen <i> [angle]` | Spend 1 action point to set an off-ball screen on offense. The angle defaults to the current heading. Repeat `screen <i>` to cancel for free. |
| `steal <i>` | Attempt to strip the ball handler assigned to defender i. |
| `matchup <i> <j>` | Spend action points to assign defender i to opponent j. |
| `focus <i> <mark\|boxout> [on\|off]` | Enable, disable, or toggle marking and boxing out independently. Multiple active foci penalize relevant contests. |
| `pass <j>` | Pass to teammate j, e.g. `pass 1`. |
| `proceed` | Advance from offense to defense, or resolve the turn and start the next one. |
| `show <i>` | Inspect position, abilities, stamina, and other details, e.g. `show 0`. |
| `exit` | Quit. |

### Reading the court

`0–4` represent Team A (initial offense) and `A–E` represent Team B (initial defense). `>` indicates facing, `|` marks the sidelines and center line, and `-` marks the top and bottom edges.

| Radians | Degrees | Direction |
| --- | --- | --- |
| 0 | 0° | Right |
| π/2 | 90° | Up |
| π | 180° | Left |
| 3π/2 | 270° | Down |

For each contest the console shows each player's name, ability, die roll, modifiers, and the difference between the two totals.

## AI snapshots

After each console command, the engine writes `game_state.json`, `feasible_skills_A.json`, and `feasible_skills_B.json` as UTF-8 without a BOM, with `schema_version` 2. The encoder ignores the obsolete `.txt` files. Each JSON file replaces its predecessor via a temporary file. Check that all three share a `snapshot_id` and reread the entire set if they differ. Python can read them directly with `json.load()`.

- Global fields include `score` in A/B order, `current_turn_side`, `current_offense_side`, and `shot_clock`.
- `teams[].players[]` holds full player states. `side` is 0 for A and 1 for B. `index` is the team slot. Empty slots remain `null`.
- `matchup_target` and `pass_target` reference a player as `{ "side": 0, "index": 1 }` or use `null` for no target. A pass target exists only while a pass awaits resolution.
- `buffs` lists attached permanent and timed effects. An empty list is `[]`. For example, `[{ "type": "BoardGame.Buffs.PocketPassCatchBuff", "stacks": null, "turns_left": 1 }]` represents a buff with one refresh left. `stacks` is `null` for nonstacking effects and `0` for stackable effects with no stacks yet. `turns_left` counts calls to `RefreshAll` until removal, or is `null` without a timer. Events may remove effects early. The snapshot omits whether conditional effects are active.
- Imbalance can consume up to the remaining action points. The actual deduction counts toward spending this turn and affects the defense's subsequent allowance. The snapshot omits a separate spending total.
- `position` uses feet. `direction_rad` and nullable `speed_up_angle_rad` use radians. Values retain precision beyond the display rounding.
- `defense_foci` is an array of strings. `abilities` holds context-free values. `feasible_skills` and `custom_skills` flag availability for built-in and custom skills. Also check whose turn it is.

## Legal action templates (schema version 2)

Each side's file contains `side`, `current_turn_side`, `current_offense_side`, `is_current_turn`, and `actions`. The waiting side receives `actions: []` even if individual skills appear available.

Each template contains `action_id`, `command`, `actor` (`{side,index}`), `skill_id`, and `parameters`. Built-in skills use command names and custom skills use full registered names. `proceed` has a `null` actor. The list includes `proceed` and, on defense, `focus` with Mark or BoxOut and an explicit `enabled` boolean.

Parameters follow skill argument order.

- `continuous` gives numeric `min` and `max`, flags `min_inclusive` and `max_inclusive`, `optional`, and a descriptive `note`.
- `player` lists `{side,index}` references in `targets`.
- `enum` lists string options in `values`.
- `boolean` takes an explicit true or false value.

Omitted optional arguments use the skill defaults. Movement limits are estimates. Collisions and random interference during execution may change the destination. This interface covers command entry. The interactive console still handles the tip and positioning separately.

[Training's encoder](../Training/README.md) converts snapshots to NumPy `float32` arrays and `.npz` archives. Use `torch.from_numpy` to create PyTorch tensors.

## Replay viewer

The replay viewer replaces the live court window. The console no longer prompts for visualization. From `Kernel`, open a local recording with

```powershell
dotnet run -- replay "../Training/artifacts/runs/replay-demo.jsonl"
```

Alternatively, run `dotnet run -- replay` and use the button to open a recording. Left and Right step through events. Home and End jump to the endpoints. Space toggles playback at 500 ms per step. Select a game at the top or seek with the bottom slider. Step 0 is the initial state. Step n shows the state after action n.

The right panel shows actions, rewards, events, scores, and full player states. An orange ring marks the ball handler. The viewer reads recorded snapshots directly without applying rules or rerolling dice. It cannot reconstruct missing paths, colliders, or roll details. The local demo used a random policy and ended 0–2 after 200 steps at `max_steps`. It does not measure trained performance.

Seeking resets the details panel to the top. New trajectories store the full engine output for each step in `info.terminal_output` and display it below the action. Older recordings cannot recover missing logs. A local example with logs is `../Training/artifacts/runs/replay-demo-with-logs.jsonl`.
