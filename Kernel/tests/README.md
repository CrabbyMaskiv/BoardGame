# Kernel regression tests

This standalone console project needs no test framework. The game excludes the test sources. From `Kernel`, run

```powershell
dotnet run --project tests/BoardGame.Tests.csproj
```

This replaces `dotnet run -- verify`. From another directory, pass the absolute project path. The entry point locates Kernel from the build directory and loads rosters from `Kernel/Config`.

`Verify.cs` checks dice seeds, attribute modifiers, roster configuration, buffs, turns, and JSON snapshots. Failures return a nonzero exit code. Generated snapshots go to `Kernel/artifacts/tests/snapshots`. Tests leave the input rosters unchanged.
