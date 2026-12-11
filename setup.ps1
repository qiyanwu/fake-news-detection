param(
    [string]$DataDir = "",
    [string]$VenvDir = ".venv",
    [switch]$WithEmbeddings
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Test-Py([string]$exe, [string[]]$pre) {
    try {
        $v = & $exe @pre -c "import sys;print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -ne 0) { return $false }
        $parts = "$v".Trim().Split('.')
        return ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 10 -and [int]$parts[1] -le 12)
    } catch { return $false }
}

$candidates = @(
    @{ exe = "py"; pre = @("-3.12") }, @{ exe = "py"; pre = @("-3.11") }, @{ exe = "py"; pre = @("-3") },
    @{ exe = "python3"; pre = @() }, @{ exe = "python"; pre = @() },
    @{ exe = "$env:LOCALAPPDATA\Programs\PythonNuget\pkg\tools\python.exe"; pre = @() }
)
foreach ($v in 12, 11, 10) {
    $candidates += @{ exe = "$env:LOCALAPPDATA\Programs\Python\Python3$v\python.exe"; pre = @() }
}
foreach ($d in "$env:USERPROFILE\miniconda3", "$env:USERPROFILE\anaconda3", "C:\ProgramData\miniconda3", "C:\ProgramData\anaconda3") {
    $candidates += @{ exe = "$d\python.exe"; pre = @() }
}
$py = $null
foreach ($c in $candidates) {
    if (Test-Py $c.exe $c.pre) { $py = $c; break }
}
if (-not $py) {
    Write-Host "No Python 3.10-3.12 found. This script never installs software."
    Write-Host "Install Python 3.12 from https://www.python.org/downloads/ (tick 'Add to PATH'), then re-run."
    exit 1
}
Write-Host "Using Python: $($py.exe) $($py.pre -join ' ')"

& $py.exe @($py.pre) -m venv $VenvDir
if ($LASTEXITCODE -ne 0) { Write-Host "venv creation failed"; exit 1 }
$venvAbs = (Resolve-Path $VenvDir).Path
$vpy = Join-Path $venvAbs "Scripts\python.exe"
Set-Content -Path (Join-Path $PSScriptRoot ".venvpath") -Value $venvAbs -Encoding ascii

& $vpy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Write-Host "pip upgrade failed"; exit 1 }
& $vpy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "pip install failed. If you see path-length errors, re-run with -VenvDir C:\fn-venv"
    exit 1
}
if ($WithEmbeddings) {
    & $vpy -m pip install -r requirements-embeddings.txt
    if ($LASTEXITCODE -ne 0) { Write-Host "embeddings install failed"; exit 1 }
}

$raw = Join-Path $PSScriptRoot "data\raw"
New-Item -ItemType Directory -Force $raw | Out-Null
foreach ($f in "Fake.csv", "True.csv") {
    $dst = Join-Path $raw $f
    if (-not (Test-Path $dst)) {
        $src = if ($DataDir) { Join-Path $DataDir $f } else { "" }
        if ($src -and (Test-Path $src)) { Copy-Item $src $dst }
        else {
            Write-Host "Missing $f. Re-run with -DataDir <folder containing Fake.csv and True.csv> or copy it to data\raw."
            exit 1
        }
    }
}

& $vpy -c "import pandas, numpy, scipy, sklearn, ftfy, matplotlib, joblib; print('imports ok')"
if ($LASTEXITCODE -ne 0) { Write-Host "smoke import failed"; exit 1 }
& $vpy -m pytest -q
if ($LASTEXITCODE -ne 0) { Write-Host "tests failed"; exit 1 }
Write-Host "Setup complete. Next: .\run.ps1   (or .\run.ps1 -Quick for a fast smoke run)"
