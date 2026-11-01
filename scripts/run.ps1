$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonPath = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonPath)) { $PythonPath = "python" }
& $PythonPath (Join-Path $RepoRoot "manage.py") @args
exit $LASTEXITCODE
