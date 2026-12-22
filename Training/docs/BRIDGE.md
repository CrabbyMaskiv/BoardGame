# Training bridge

## Getting started

Build once from Kernel.

```powershell
dotnet build
```

Run two automated games from Training.

```powershell
python -m pip install -r requirements-neural.txt
python train.py --episodes 2 --seed 12345 --config examples/training_config.json --output artifacts/runs/trajectories.jsonl
```

Each run creates a new output file exclusively. Choose a different name for the next run to preserve existing trajectories.
By default, `train.py` uses one QNetwork for both teams and selects the highest-scoring legal candidate.
Without `--checkpoint`, weights start randomly and remain untrained. Collection never updates parameters.
Use `--policy random` for the random baseline with periodic `proceed` commands. It requires only `requirements.txt`.
Neural runs save matching `.model.pt` weights beside the trajectory and record the model and encoding versions. See the [model guide](MODEL.md).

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

`GameEnvironment(kernel_dir=..., command=..., timeout=30)` accepts an engine directory, startup command, and response timeout.
The default command runs the Debug DLL directly without rebuilding each game. For Release builds, specify the DLL path in `command`.
Use each environment sequentially from one caller. For parallel collection, create separate environments, each with its own C# process.

## Configuration

| Field | Default | Meaning |
|---|---|---|
| rosters | Five nulls per team | Two arrays of 1–5 players each. Null or an empty string selects a RosterLoader default. Other strings specify player JSON paths. |
| target_score | 21 | End the task when either team reaches this score. |
| max_steps | 2000 | Command limit to prevent loops of free actions. |
| offense_mode | normal | Use normal or fast for new possessions. The opening tip always leads to a normal setup. |
| learned_setup | false | Use the Python formation callback for 5v5 half-court setups. See [setup training](SETUP.md). |

Relative player paths resolve from Kernel regardless of the configuration file's location. Missing files and unknown configuration fields raise errors.
By default, `FixedSetupPolicy` handles the jump ball, positioning, and transition assignments. The AI learns decisions during regular play.

- Choose the highest base Reach for the opening tip. For a normal setup, select the handler by highest base Ball Handling, then Speed, then roster order.
- Place the handler at midcourt `(0,0)`. Assign other players in descending base Shooting order to the wings `(20,18)` and `(20,-18)`, corner `(32,22)`, and low post `(34,-6)`. Mirror x for Team B on offense. Shorter rosters use the first positions. Base ratings avoid evaluating position-dependent buffs before placement.
- For normal setups, rank defenders by base Strength and Reach. Place each about 4 feet from their assignment toward the basket, facing the opponent. With unequal rosters, cover distinct opponents first, then stagger help defenders.
- Initial assignments cost no AP and ignore points left from the previous possession. Voluntary switches during play still incur normal skill costs.
- With `offense_mode=normal`, reset positions at the start and on each new possession with 16 seconds on the clock. The spacing resembles basketball, while repositioning follows the board game rules.
- With `offense_mode=fast`, use a normal opening setup, then retain positions with a 24-second clock. The player making a steal or defensive rebound keeps the ball. Other transitions without a specific recipient default to player 0. In roster order, assign defenders to the nearest unassigned opponent without moving anyone. Offensive rebounds retain possession under the existing rules.
- Configuration fixes the mode regardless of live or dead ball status. The AI can move, pass, and switch once setup ends.
`TrainingInteraction` handles known prompts only. An unknown prompt ends the game with an error instead of waiting for input.

Seeds are signed 32-bit integers. Python's `reset` generates and records one if omitted.
Seed before each game. Reproduction requires identical rules, runtime, configuration, and roll order. Save the code version and roster files with the trajectory.

## How the components work together

```text
train.py or your learning program
    → policy.py generates candidates and calls QNetwork in model.py
    → environment.py manages processes, request IDs, timeouts, reset/step/close
    → Program.cs enters train mode
    → TrainingHost.cs handles line-delimited JSON and separates logs from responses
    → GameAdapter.cs handles initialization, rewards, termination, state, and events
    → ActionExecutor.cs validates templates and constructs shared commands
    → CommandDispatcher runs HandleMove, HandlePass, HandleCustom, and related handlers
    → Existing skills and MatchManager resolve play
```

`ConsoleCommandLoop` calls the same `CommandDispatcher` so both paths share skill execution.
`RosterLoader` loads players for both modes. Invalid training configurations fail immediately. The console can still substitute default players for missing files.
`MatchManager` remains a singleton with a hook to replace `IGameInteraction` before initialization. Python's `reset` replaces the process to clear the previous game.
Ordinary startup retains its own logging and interactive prompts.

## What one step means

One step executes one command. A turn may take several commands and a step may consume no game time.
Movement and shot or pass preparation can leave control with the same side. `proceed` delegates phase changes and resolution to Kernel.
A new possession triggers automatic positioning within the same step before the next ordinary decision.

The returned `observation` contains four fields.

- `decision_side` identifies the next decision maker, or `null` at the end.
- `phase` is `action` or `finished`.
- `state` uses `schema_version=2`.
- `feasible` contains templates for A and B in order, sharing the state's `snapshot_id`.

Final states retain templates for encoding and value estimation after truncation. Check `terminated` and `truncated` before continuing. The environment rejects steps after the game ends.
Protocol version 1 evolves independently of the snapshot and encoder versions. The bridge assembles templates and state in memory without file polling.

For the net-score baseline, `rewards` always follows A/B order. Team A receives its points gained this step minus B's points gained. B receives the opposite value.
The scoring team receives credit even when a defender issued the last command.
Reaching `target_score` sets `terminated`. Hitting `max_steps` first sets `truncated`. Termination takes priority if both occur together.
`info` includes `episode_id`, `step_id`, `seed`, `acting_side`, `config`, `events`, and `termination_reason`.
Each event's `type` is the existing GameEvent class name. Its `data` contains fields serialized in snake_case.

## Wire protocol

Send one JSON request per line. Start `request_id` at a positive value and increase it strictly. Requests cannot be replayed.
Initialize one game per process. A separate sampling process can issue repeated `sample_setup` requests with fresh seeds and rosters, but it cannot advance a game.

By default each request receives one response. With `learned_setup`, an intermediate message containing `setup`, `request_id` and `protocol_version` can arrive during initialization, a step or sampling. Reply immediately on the same stream with the same `request_id` and a `formation` object. The original request then completes. The Python environment handles this exchange. Invalid placements terminate that process.

```json
{"request_id":1,"command":"initialize","seed":12345,"config":{"rosters":[[null],[null]]}}
{"request_id":2,"command":"step","action":{"action_id":"proceed","actor":null,"parameters":{}}}
{"request_id":3,"command":"close"}
```

A successful response has the form `{protocol_version, request_id, ok:true, result}`.
An error response has the form `{protocol_version, request_id, ok:false, error:{code,message,fatal}}`.
Invalid actions fail before execution without advancing the game or `step_id`. Python raises `KernelError` with `fatal=false`. Correct the action and continue.
A legal action that fails or meets an obstacle still counts as a step. `action_accepted` does not guarantee a basket or arrival at the intended position.
Execution exceptions may leave partially changed state. The bridge reports `fatal=true` and closes the process. Call `reset` and exclude the exception from ordinary terminal experience.
Python closes the environment on timeout and never retries automatically. A background reader drains stderr to prevent blocking. Read the latest 100 lines through `recent_logs`.

Actions follow `encoder.encode_action`. Only trailing optional parameters may be omitted to preserve `CommandDispatcher` positional semantics.
Templates establish legality. Kernel determines collisions, random interference, and actual outcomes during execution.

## Verification and limitations

```powershell
# Kernel
dotnet run --project tests/BoardGame.Tests.csproj
# Training
python -m unittest discover -s tests -v
```

Integration tests cover console and training parity, seeded replay, process isolation, positioning across possessions, invalid actions, scoring, termination and truncation, custom passes, encoder compatibility, and timeout shutdown.
`PendingPass` retains the unresolved custom skill instance. Standard and custom passes share the same resolution path.

The encoder exposes buff activation but omits some pending skill identities, so observations may lack the Markov property.
The bridge does not restore saved engine state. Training's `learning.py` and `learn.py` provide optimization and experience replay. See [learning design](LEARNING.md).
