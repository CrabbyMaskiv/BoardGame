# Repository layout

```text
Board Game/
├─ Kernel/
│  ├─ BoardGame.csproj           Game project
│  ├─ Program.cs                 Console and training entry point
│  ├─ build.ps1                  .NET build script
│  ├─ src/
│  │  ├─ Core/                   Games, players, state, dice, turns, interfaces
│  │  ├─ Skills/                 Skill implementations
│  │  ├─ Buffs/                  Buffs and attribute effects
│  │  ├─ Transform/              Coordinates, vectors, colliders
│  │  ├─ Debugging/              Command dispatch, console loop, replay viewer
│  │  ├─ IO/                     Roster loading and snapshot serialization
│  │  └─ TrainingBridge/         JSON protocol, adapters, training interaction
│  ├─ Config/                    Runtime roster files
│  ├─ tests/                     BoardGame.Tests.csproj and verification code
│  ├─ docs/                      Rulebook, layout, local project proposal
│  ├─ artifacts/
│  │  ├─ tests/                  Generated test snapshots
│  │  └─ legacy-validation/      Contents of the former .validation-bin
│  ├─ bin/, obj/                 SDK build products
│  └─ publish/                    Previous published build
└─ Training/
   ├─ train.py                   Game collection
   ├─ environment.py             Engine process communication
   ├─ encoder.py, vocabulary.json  State and action encoding
   ├─ model.py, policy.py        Network and action selection
   ├─ requirements*.txt          Dependencies
   ├─ tests/
   │  ├─ test_*.py               Regression suites
   │  ├─ paths.py                Shared test paths
   │  └─ fixtures/               Fixed snapshot inputs
   ├─ examples/                  Actions and training configuration
   ├─ docs/                      Bridge, model, learning, and focus guides
   └─ artifacts/
      ├─ tests/                  Temporary test files
      ├─ encoder/                Encoded data
      └─ runs/                   Default trajectory and model weight output
```

Moving the C# sources preserved namespaces, registered skill names, the project location, and the game DLL path. The test project references the game and can access the required `internal` members. The production assembly excludes test code. Python modules remain at the Training root to preserve imports and direct execution.

Keep fixed inputs in `tests/fixtures`, examples in `examples`, and reproducible output in `artifacts`. Git ignores `artifacts`, `bin`, and `obj`. Existing validation files and models were retained, including the migration from `Kernel/.validation-bin` to `Kernel/artifacts/legacy-validation`.

`Config/player_debug.json` and `Config/player_example.json` retain their paths for manual debugging and external tools. Rebuild the published copy before relying on `publish` for current behavior.
