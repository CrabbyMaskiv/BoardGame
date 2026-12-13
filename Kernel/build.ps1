param([ValidateSet('Debug', 'Release')][string]$Configuration = 'Debug')

$ErrorActionPreference = 'Stop'
dotnet build (Join-Path $PSScriptRoot 'BoardGame.csproj') --configuration $Configuration
exit $LASTEXITCODE
