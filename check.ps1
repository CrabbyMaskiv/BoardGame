$ErrorActionPreference = "Stop"
Push-Location "$PSScriptRoot/Kernel"
try {
    dotnet run --project tests/BoardGame.Tests.csproj
    if ($LASTEXITCODE) { throw "Kernel tests failed" }
    Set-Location "$PSScriptRoot/Training"
    python -m unittest discover -s tests
    if ($LASTEXITCODE) { throw "Training tests failed" }
} finally {
    Pop-Location
}
