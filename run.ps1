param(
    [switch]$Quick,
    [switch]$WithEmbeddings,
    [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Rest
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$venv = ".venv"
if (Test-Path ".venvpath") { $venv = (Get-Content ".venvpath" -Raw).Trim() }
$vpy = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $vpy)) { Write-Host "Venv not found. Run setup.ps1 first."; exit 1 }
$a = @("-m", "fakenews.run_experiments")
if ($Quick) { $a += "--quick" }
if ($WithEmbeddings) { $a += "--with-embeddings" }
if ($Rest) { $a += $Rest }
$ErrorActionPreference = "Continue"  # python logs to stderr; don't treat as errors
& $vpy @a
exit $LASTEXITCODE
