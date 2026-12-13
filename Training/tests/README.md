# Training tests

Build Kernel first. From `Training`, run the full suite with

```powershell
python -m unittest discover -s tests -v
```

To run individual suites, choose one of these commands.

```powershell
python -m unittest -v tests.test_encoder
python -m unittest -v tests.test_environment
python -m unittest -v tests.test_model
```

- `test_encoder.py` checks encoding, perspective, masks, and constraints.
- `test_environment.py` checks C# communication, shared `CommandDispatcher` behavior, replay, rewards, and termination.
- `test_model.py` checks the network, candidate actions, weight persistence, and parameter stability during inference.
- `fixtures/` holds versioned input snapshots separate from training trajectories.
- `paths.py` locates Kernel, Training, fixtures, and temporary output.

Environment and model integration tests require `Kernel/bin/Debug/net8.0-windows/BoardGame.dll`. Model tests also require the packages in `requirements-neural.txt`. Tests clean up temporary files under `Training/artifacts/tests` on normal exit.
