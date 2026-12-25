$ErrorActionPreference = "Stop"

$IrisHome = if ($env:IRIS_HOME) { $env:IRIS_HOME } else { Join-Path $HOME ".iris" }
$RepoUrl = if ($env:IRIS_REPO_URL) { $env:IRIS_REPO_URL } else { "https://github.com/Shrisal/Iris-Agent.git" }
$InstallDir = if ($env:IRIS_INSTALL_DIR) { $env:IRIS_INSTALL_DIR } else { Join-Path $IrisHome "agent" }

Write-Host "==> Installing Iris Agent into $InstallDir"
foreach ($sub in @("", "sessions", "skills", "plans", "backups", "gateway")) {
    $p = if ($sub) { Join-Path $IrisHome $sub } else { $IrisHome }
    New-Item -ItemType Directory -Force -Path $p | Out-Null
}

if (Test-Path (Join-Path $InstallDir ".git")) {
    Write-Host "==> Updating existing checkout"
    git -C $InstallDir pull --ff-only
} else {
    git clone $RepoUrl $InstallDir
}

$VenvDir = Join-Path $InstallDir ".venv"
if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "==> Installing with uv"
    uv venv $VenvDir
    uv pip install --python (Join-Path $VenvDir "Scripts\python.exe") -e "$InstallDir[tui]"
} else {
    Write-Host "==> Installing with python -m venv"
    python -m venv $VenvDir
    & (Join-Path $VenvDir "Scripts\pip.exe") install --upgrade pip
    & (Join-Path $VenvDir "Scripts\pip.exe") install -e "$InstallDir[tui]"
}

$CfgDst = Join-Path $IrisHome "config.yaml"
if (-not (Test-Path $CfgDst)) {
    Copy-Item (Join-Path $InstallDir "cli-config.yaml.example") $CfgDst
}
$EnvDst = Join-Path $IrisHome ".env"
if (-not (Test-Path $EnvDst)) {
    Copy-Item (Join-Path $InstallDir ".env.example") $EnvDst
}

Write-Host ""
Write-Host "Iris Agent installed!"
Write-Host "  Run: $(Join-Path $VenvDir 'Scripts\iris.exe') setup"
Write-Host "  Then: $(Join-Path $VenvDir 'Scripts\iris.exe')"
