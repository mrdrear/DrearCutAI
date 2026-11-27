# DrearCut AI — сборка Windows-приложения
#
# Использование:
#   powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -SkipSmoke
#
# Результат:
#   dist\DrearCutAI\DrearCutAI.exe      (portable onedir)
#   dist\installer\DrearCutAI-Setup-*.exe (если найден Inno Setup)

param(
    [switch]$SkipSmoke,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "== DrearCut AI: проверка Python ==" -ForegroundColor Cyan
python -c "import sys; assert sys.version_info >= (3, 12); print(sys.version)"

Write-Host "== DrearCut AI: PyInstaller ==" -ForegroundColor Cyan
python -m PyInstaller --version

Write-Host "== DrearCut AI: очистка и сборка ==" -ForegroundColor Cyan
python -m PyInstaller --noconfirm --clean "DrearCutAI.spec"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller завершился с ошибкой." }

$Exe = Join-Path $Root "dist\DrearCutAI\DrearCutAI.exe"
if (-not (Test-Path $Exe)) { throw "Не найден $Exe" }

$Version = python -c "import drearcut; print(drearcut.__version__)"
$BuildInfo = @"
DrearCut AI by Mr Drear
Version: $Version
Built: $(Get-Date -Format "yyyy-MM-dd HH:mm:ss")
Python: $(python --version 2>&1)
Components/models are downloaded by the application on first use.
"@
Set-Content -Path (Join-Path $Root "dist\DrearCutAI\BUILD_INFO.txt") -Value $BuildInfo -Encoding UTF8

if (-not $SkipSmoke) {
    Write-Host "== DrearCut AI: смоук-тест собранного EXE ==" -ForegroundColor Cyan
    $SmokeOut = Join-Path $env:TEMP "drearcut_smoke_result.txt"
    Remove-Item $SmokeOut -ErrorAction SilentlyContinue
    $env:QT_QPA_PLATFORM = "offscreen"
    $env:DREARCUT_SMOKE_TEST = "1"
    $env:DREARCUT_SMOKE_OUTPUT = $SmokeOut
    $Process = Start-Process -FilePath $Exe -PassThru -Wait
    Remove-Item Env:\DREARCUT_SMOKE_TEST -ErrorAction SilentlyContinue
    Remove-Item Env:\DREARCUT_SMOKE_OUTPUT -ErrorAction SilentlyContinue
    if ($Process.ExitCode -ne 0) {
        throw "Смоук-тест EXE завершился с кодом $($Process.ExitCode). Журнал: $env:LOCALAPPDATA\DrearCutAI\logs"
    }
    if (-not (Test-Path $SmokeOut)) { throw "Смоук-тест не создал файл результата." }
    Get-Content $SmokeOut
}

if (-not $SkipInstaller) {
    $IsccCandidates = @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    )
    $Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($Iscc) {
        Write-Host "== DrearCut AI: установщик Inno Setup ==" -ForegroundColor Cyan
        & $Iscc (Join-Path $Root "installer\DrearCutAI.iss")
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup завершился с ошибкой." }
        Get-ChildItem (Join-Path $Root "dist\installer") | Select-Object Name, Length
    } else {
        Write-Warning "Inno Setup 6 не найден. Установите его и запустите:`n  winget install JRSoftware.InnoSetup`nзатем:`n  scripts\build_installer.ps1"
    }
}

Write-Host "== Готово ==" -ForegroundColor Green
Write-Host "Portable:  $Exe"
