$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ScriptPath = Join-Path $ProjectRoot "iasc_asteroid_finder.py"
$DataRoot = Join-Path $ProjectRoot "datasets"
$OutputRoot = Join-Path $ProjectRoot "IASC_Auto_Results"

$Candidates = @(
    "C:\Users\C2007\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe",
    "python",
    "py"
)

$Python = $null
foreach ($Candidate in $Candidates) {
    try {
        & $Candidate -c "import numpy, PIL" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $Python = $Candidate
            break
        }
    } catch {
    }
}

if (-not $Python) {
    Write-Host "No Python with numpy and Pillow was found."
    Write-Host "Install dependencies with a Python that has pip:"
    Write-Host "  python -m pip install -r `"$ProjectRoot\requirements.txt`""
    exit 1
}

& $Python -u $ScriptPath --root $DataRoot --output $OutputRoot --known auto --prefix ZXT
