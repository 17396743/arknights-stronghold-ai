param(
    [switch]$WebOnly,
    [switch]$Overlay,
    [switch]$DryCheck,
    [int]$Port = 0
)
$ErrorActionPreference = 'Stop'
$scriptDir = $PSScriptRoot
if (-not $scriptDir) { $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path }

$pyCandidates = @(
    (Join-Path $scriptDir '.venv\Scripts\python.exe'),
    (Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'),
    (Join-Path $env:LOCALAPPDATA 'Python\bin\python.exe')
)
$pyExe = $null
foreach ($c in $pyCandidates) {
    if ($c -and (Test-Path -LiteralPath $c)) { $pyExe = $c; break }
}
if (-not $pyExe) {
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy) { $pyExe = $cmdPy.Source } else { $pyExe = 'python' }
}
$entryName = if ($WebOnly) { 'web_ui.py' } else { 'desktop_app.py' }
$entryPath = Join-Path $scriptDir $entryName

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

if ($DryCheck) {
    Write-Host ('DRY_CHECK_OK isAdmin=' + $isAdmin + ' py=' + $pyExe + ' entry=' + $entryPath + ' exists=' + (Test-Path -LiteralPath $entryPath))
    exit 0
}

$pyArgs = @('-B', '-X', 'utf8', $entryPath)
if ($WebOnly) {
    $wp = if ($Port -gt 0) { $Port } else { 8765 }
    $pyArgs += @('--host', '127.0.0.1', '--port', [string]$wp)
} else {
    if ($Port -gt 0) { $pyArgs += @('--port', [string]$Port) }
    if ($Overlay) { $pyArgs += '--overlay' }
}

if (-not $isAdmin) {
    # Start-Process joins the arguments into one string. Quote the Windows script path.
    $elevatedArgs = foreach ($item in $pyArgs) { '"' + $item + '"' }
    Start-Process -FilePath $pyExe -ArgumentList $elevatedArgs -WorkingDirectory $scriptDir -Verb RunAs
    exit 0
}

$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
& $pyExe @pyArgs
exit $LASTEXITCODE
