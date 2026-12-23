# run_cageskin_ui_probe.ps1 — Deterministic real-GUI Sidebar UI Probe for CageSkin (EN + IT).
param(
    [int]$TimeoutSeconds = 90
)

$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'

$blender = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
if (-not (Test-Path $blender)) {
    throw "BLENDER_NOT_FOUND | $blender"
}

$probeScript = Join-Path $PSScriptRoot "cageskin_ui_probe.py"
if (-not (Test-Path $probeScript)) {
    throw "PROBE_SCRIPT_NOT_FOUND | $probeScript"
}

$outDir = if ($env:CAGESKIN_GUI_OUT) { $env:CAGESKIN_GUI_OUT } else { Join-Path ([IO.Path]::GetTempPath()) "cageskin_gui" }
$env:CAGESKIN_GUI_OUT = $outDir
if (-not (Test-Path $outDir)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}

$reportPath = Join-Path $outDir "ui_report.txt"
$stdoutLog = Join-Path $outDir "blender_stdout.log"
$stderrLog = Join-Path $outDir "blender_stderr.log"
Remove-Item $reportPath, $stdoutLog, $stderrLog -ErrorAction SilentlyContinue
Remove-Item (Join-Path $outDir "cageskin-ui-*.png"), (Join-Path $outDir "cageskin-full-*.png") -ErrorAction SilentlyContinue

$proc = Start-Process -FilePath $blender `
    -ArgumentList @('--factory-startup', '--no-window-focus', '--python', ('"' + $probeScript + '"')) `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -PassThru

$timedOut = $false
try {
    if (-not $proc.WaitForExit($TimeoutSeconds * 1000)) {
        $timedOut = $true
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
}
catch {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    throw
}

if ($timedOut) {
    Write-Output "UI_PROBE_FAIL | reason=timeout | seconds=$TimeoutSeconds"
    exit 1
}

if (-not (Test-Path $reportPath)) {
    Write-Output "UI_PROBE_FAIL | reason=report_missing | path=$reportPath"
    if (Test-Path $stderrLog) { Get-Content $stderrLog | Write-Output }
    exit 1
}

$reportLines = Get-Content $reportPath -Encoding UTF8
$probeErrors = @($reportLines | Where-Object { $_ -match '^PROBE_ERROR ' })
if ($probeErrors.Count -gt 0) {
    $probeErrors | Write-Output
    Write-Output "UI_PROBE_FAIL | reason=probe_error"
    exit 1
}

$summaries = @($reportLines | Where-Object { $_ -match '^UI_SUMMARY ' })
$totalFlagged = 0
$badSummaries = 0
foreach ($s in $summaries) {
    Write-Output $s
    if ($s -match 'flagged=(\d+)') {
        $f = [int]$Matches[1]
        $totalFlagged += $f
        if ($f -ne 0) { $badSummaries += 1 }
    } else {
        $badSummaries += 1
    }
}

$shots = @($reportLines | Where-Object { $_ -match '^UI_SHOT ' })
$validShots = 0
foreach ($lang in @("en", "it")) {
    $png = Join-Path $outDir "cageskin-ui-$lang.png"
    if (-not (Test-Path $png)) {
        Write-Output "UI_PROBE_FAIL | reason=missing_png | lang=$lang | path=$png"
        exit 1
    }
    $shotLine = $shots | Where-Object { $_ -match "lang=$lang " } | Select-Object -First 1
    if ($shotLine) { Write-Output $shotLine }
    if ($shotLine -match 'size=(\d+)x(\d+) std=([0-9.]+)') {
        $w = [int]$Matches[1]
        $h = [int]$Matches[2]
        $std = [double]$Matches[3]
        if ($w -lt 200 -or $h -lt 200 -or $std -lt 8.0) {
            Write-Output "UI_PROBE_FAIL | reason=invalid_png_metrics | lang=$lang | w=$w h=$h std=$std"
            exit 1
        }
        $validShots += 1
    } else {
        Write-Output "UI_PROBE_FAIL | reason=missing_shot_metrics | lang=$lang"
        exit 1
    }
}

$truncLines = @($reportLines | Where-Object { $_ -match '^UI_TEXT (TRUNC\?|NOWIDTH) ' })
if ($truncLines.Count -gt 0) {
    Write-Output "--- Flagged UI_TEXT lines ---"
    $truncLines | Write-Output
}

if ($summaries.Count -lt 2 -or $badSummaries -gt 0 -or $totalFlagged -ne 0 -or $validShots -lt 2) {
    Write-Output "UI_PROBE_FAIL | summaries=$($summaries.Count) | flagged=$totalFlagged | validShots=$validShots"
    Write-Output "flagged=$totalFlagged"
    exit 1
}

Write-Output "UI_PROBE_OK | summaries=$($summaries.Count) | valid_shots=$validShots | report=$reportPath"
Write-Output "flagged=$totalFlagged"
exit 0
