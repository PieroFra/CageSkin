$ErrorActionPreference = "Stop"
$tag  = "v040_20261223_230943"
$base = Join-Path $env:TEMP "opencode\cageskin_gui\$tag"
$evid = Join-Path $base "evidence"
$cfg  = Join-Path $base "config"
$scr  = Join-Path $base "scripts"
$shots = Join-Path $base "shots"

$env:BLENDER_USER_CONFIG    = $cfg
$env:BLENDER_USER_SCRIPTS   = $scr
$env:BLENDER_USER_RESOURCES = $base

$env:GATE_BASE     = $base
$env:GATE_EVIDENCE = $evid
$env:GATE_SHOTS    = $shots
$env:GATE_ZIP      = "c:\Users\checc\Desktop\BLENDER ADDONS\CageSkin\dist\cageskin-0.4.0.zip"
$env:GATE_ASSET    = "c:\Users\checc\Desktop\BLENDER ADDONS\FlexForge\_esperimenti\demo_hq\dl\Xbot.glb"
$env:GATE_ROOT     = "c:\Users\checc\Desktop\BLENDER ADDONS\CageSkin"

$sha = (Get-FileHash -Algorithm SHA256 $env:GATE_ZIP).Hash.ToLower()
[IO.File]::WriteAllText((Join-Path $evid "zip_sha256.txt"), "$sha`n")
Write-Host "ZIP_SHA256 $sha"

$procsBefore = @(Get-Process blender -ErrorAction SilentlyContinue)
Write-Host "BLENDER_PROCS_BEFORE $($procsBefore.Count)"
foreach ($bp in $procsBefore) { Write-Host "BLENDER_BEFORE pid=$($bp.Id)" }

$bl = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
$stdout = Join-Path $evid "gate_console.txt"
$stderr = Join-Path $evid "gate_stderr.txt"
$driver = Join-Path $scr "gate_driver.py"
$started = Get-Date
Write-Host "LAUNCH_AT $($started.ToString('yyyy-MM-dd HH:mm:ss'))"
Write-Host "BLENDER_EXE $bl"

$p = Start-Process -FilePath $bl -ArgumentList @('--factory-startup','--no-window-focus','--python',$driver) -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
[IO.File]::WriteAllText((Join-Path $evid "blender.pid"), "$($p.Id)")
Write-Host "BLENDER_PID $($p.Id)"

$finished = $p.WaitForExit(240000)
$ended = Get-Date
Write-Host "WAIT_FINISHED $finished"
Write-Host "RUNTIME_SECONDS $([int]($ended - $started).TotalSeconds)"
if ($finished) { Write-Host "EXITCODE $($p.ExitCode)" } else { Write-Host "BUDGET_EXCEEDED kill pid $($p.Id)"; Stop-Process -Id $p.Id -Force; Start-Sleep -Seconds 2 }

$alive = @(Get-Process blender -ErrorAction SilentlyContinue)
Write-Host "BLENDER_PROCS_AFTER $($alive.Count)"
foreach ($bp in $alive) { Write-Host "BLENDER_ALIVE pid=$($bp.Id)"; if ($bp.Id -eq $p.Id) { Write-Host "SWEEP_KILL_OWN_PID $($bp.Id)"; Stop-Process -Id $bp.Id -Force } }
Start-Sleep -Seconds 1
$alive2 = @(Get-Process blender -ErrorAction SilentlyContinue)
Write-Host "BLENDER_PROCS_FINAL $($alive2.Count)"

Write-Host "STDOUT_BYTES $((Get-Item $stdout).Length)"
Write-Host "STDERR_BYTES $((Get-Item $stderr).Length)"
Write-Host "VERDICT_LINE_BEGIN"
Select-String -Path $stdout -Pattern "GUI_GATE_RISULTATO" | ForEach-Object { Write-Host $_.Line }
Write-Host "VERDICT_LINE_END"
Write-Host "STDERR_TAIL_BEGIN"
Get-Content $stderr -Tail 25
Write-Host "STDERR_TAIL_END"
Write-Host "LAUNCH_SCRIPT_END"
