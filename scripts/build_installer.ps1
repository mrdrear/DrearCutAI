# Сборка установщика DrearCut AI (требуется установленный Inno Setup 6).
#   winget install --id JRSoftware.InnoSetup -e
#   powershell -ExecutionPolicy Bypass -File scripts\build_installer.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Exe = Join-Path $Root "dist\DrearCutAI\DrearCutAI.exe"
if (-not (Test-Path $Exe)) {
    throw "Сначала соберите приложение: scripts\build_windows.ps1 -SkipInstaller"
}

$Candidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) {
    throw "Inno Setup 6 не найден. Установите: winget install --id JRSoftware.InnoSetup -e"
}

& $Iscc (Join-Path $Root "installer\DrearCutAI.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup завершился с ошибкой." }

Get-ChildItem (Join-Path $Root "dist\installer") | Select-Object Name, Length
