$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
function Test-ViewerPython([string]$Exe) {
    if (!(Test-Path -LiteralPath $Exe -PathType Leaf)) {return $false}
    & $Exe -I -B -c "import sys,struct,tkinter,venv; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8; tkinter.Tcl()" 2>$null
    return ($LASTEXITCODE -eq 0)
}
if (Test-ViewerPython '.\.venv\Scripts\python.exe') {exit 0}
$base = @(".\runtime\python.exe", "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", "$env:ProgramFiles\Python312\python.exe")
$base += @(Get-Command python.exe -All -ErrorAction SilentlyContinue | Where-Object {$_.Source -notlike '*\WindowsApps\*'} | ForEach-Object {$_.Source})
$python = $base | Where-Object {Test-ViewerPython $_} | Select-Object -First 1
if (!$python) {
    $url = 'https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz'
    $sha = '51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da'
    Write-Host "Downloading private Python 3.12 runtime from GitHub (Astral)..."
    $temp = Join-Path $PSScriptRoot ([guid]::NewGuid().ToString())
    New-Item -ItemType Directory -Path $temp | Out-Null
    try {
        $bundle = "$temp\runtime.tar.gz"
        & "$env:SystemRoot\System32\curl.exe" --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time 240 --retry 1 -o $bundle $url
        if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $bundle -Algorithm SHA256).Hash -ne $sha) {throw 'Download failed or checksum mismatch. Install Python 3.12 x64 with Tk and retry.'}
        & "$env:SystemRoot\System32\tar.exe" -xzf $bundle -C $temp
        if ($LASTEXITCODE -ne 0 -or (Test-Path runtime)) {throw 'Extract into a fresh directory.'}
        Move-Item -LiteralPath "$temp\python" -Destination '.\runtime'
        $python = ".\runtime\python.exe"
        if (!(Test-ViewerPython $python)) {throw 'Install Python 3.12 x64 with Tk and retry.'}
    } finally {Remove-Item -LiteralPath $temp -Recurse -Force}
}
& $python -I -B -m venv .venv
if ($LASTEXITCODE -ne 0 -or !(Test-ViewerPython '.\.venv\Scripts\python.exe')) {throw 'Virtual environment creation failed'}
