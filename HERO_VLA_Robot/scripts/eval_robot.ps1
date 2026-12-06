# Blind A/B success-rate test of two policies on the real SO-101 (Windows laptop).
#
# Before running:
#   1) Server: scripts/serve_real_eval.sh start      (model_a on :7447, model_b on :7448)
#   2) Laptop, a SEPARATE PowerShell window, keep it open the whole time (SSH tunnel):
#        ssh -N -L 7447:127.0.0.1:7447 -L 7448:127.0.0.1:7448 <user>@<server>
#   3) Laptop:
#        powershell -ExecutionPolicy Bypass -File "$HOME\CD_Project_2\scripts\eval_robot.ps1" -Follower COM3
#
# 12 blocks x 5 episodes = 60 episodes (10 per model per target). Block order alternates
# A/B so lighting or battery drift hits both models equally. Each block is one
# lerobot-rollout session (episodic strategy): the robot runs the policy for up to
# EpisodeSec, then goes back to its start pose and waits ResetSec while you reset the scene.
# Keys during the rollout: Right arrow = end episode / reset early, Left arrow = redo
# the episode (use for setup mistakes only), Esc = stop the block.
# 12-05: demo mode is the default: blocks start by themselves after a 5 s countdown
# (Ctrl+C to stop) and no results are typed; each finished block is logged in results.csv with
# result "-". -Score brings back the Enter prompt and the s/g/f entry after every block.
# Re-running the script skips blocks already in results.csv (safe to stop and resume).
# -Only A (or B) runs just that model's 6 blocks.
param(
    [Parameter(Mandatory = $true)][string]$Follower,   # e.g. COM3
    [int]$PerBlock = 5,
    [int]$EpisodeSec = 35,       # demos took 17-30 s; Right arrow ends an episode early
    [int]$ResetSec = 10,         # time to put the bottle back; Right arrow skips the rest
    [switch]$Score,              # ask Enter before each block and s/g/f after it (old A/B test)
    [int]$Exposure = 0,          # 0 = auto exposure (12-03 reshoot); 11/27 data used 156 / gain 64 / WB 6000
    [int]$Gain = 64,             # only used when -Exposure > 0
    [int]$WhiteBalance = 6000,   # only used when -Exposure > 0
    [string]$Only = "",   # run only this model's blocks
    [switch]$OneRound,    # only blocks 1-6 (each model gets left/middle/right once); use with a bigger -PerBlock
    [string]$Mode = "chunk",   # chunk, or rtc_guided = real-time chunking: new chunk continues the old one (smoothest)
    [int]$Blend = 0,      # chunk mode only: blend this many steps where a new action chunk starts
    [double]$Refill = 0.5,     # ask for the next chunk when this many seconds of actions are left
    [string]$RobotId = "my_so101_follower",   # calibration id used for the recordings
    [string]$Root = "$HOME\CD_Project_2\data\robot\eval_shoot2"   # 11/30 A/B test used eval_ab
)
$ErrorActionPreference = "Stop"
if ($Only -and $Only -notin @("A", "B")) { throw "-Only must be A or B" }
$CD_ROOT = "$HOME\CD_Project_2"
. "$CD_ROOT\env.ps1"
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$csv = Join-Path $Root "results.csv"
if (-not (Test-Path $csv)) { "time,block,model,target,episode,result" | Out-File -Encoding ascii $csv }

$ports = @{ "A" = 7447; "B" = 7448 }
$schedule = @(
    @("A", "leftmost"), @("B", "leftmost"), @("B", "middle"), @("A", "middle"), @("A", "rightmost"), @("B", "rightmost"),
    @("B", "leftmost"), @("A", "leftmost"), @("A", "middle"), @("B", "middle"), @("B", "rightmost"), @("A", "rightmost")
)
$exp = if ($Exposure -gt 0) { ", exposure: $Exposure, gain: $Gain, white_balance: $WhiteBalance" } else { "" }
$cams = "{ front: {type: intelrealsense, serial_number_or_name: '261822074606', width: 640, height: 480, fps: 30$exp}, " +
        "wrist: {type: intelrealsense, serial_number_or_name: '262622274938', width: 640, height: 480, fps: 30} }"
if ($Mode -notin @("chunk", "rtc_guided")) { throw "-Mode must be chunk or rtc_guided" }
if ($Mode -ne "chunk" -and $Blend -gt 0) { throw "-Blend works only with -Mode chunk" }
$blendArgs = @("--inference.refill_seconds=$Refill")
if ($Blend -gt 0) {
    $blendArgs += @("--inference.chunk_merge=aligned", "--inference.blend_steps=$Blend",
                   "--inference.blend_components=[shoulder_pan.pos,shoulder_lift.pos,elbow_flex.pos,wrist_flex.pos,wrist_roll.pos,gripper.pos]")
}
$rename = '{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'

function Get-DoneBlocks {
    $rows = Import-Csv $csv
    return @($rows | ForEach-Object { [int]$_.block } | Sort-Object -Unique)
}

function Show-Summary {
    $rows = @(Import-Csv $csv)
    if ($rows.Count -eq 0) { return }
    Write-Host ""
    Write-Host "model  target      success  grasped  fail   (n)" -ForegroundColor Green
    foreach ($m in "A", "B") {
        foreach ($t in "leftmost", "middle", "rightmost", "ALL") {
            $r = @($rows | Where-Object { $_.model -eq $m -and ($t -eq "ALL" -or $_.target -eq $t) })
            if ($r.Count -eq 0) { continue }
            $s = @($r | Where-Object { $_.result -eq "s" }).Count
            $g = @($r | Where-Object { $_.result -eq "g" }).Count
            $f = @($r | Where-Object { $_.result -eq "f" }).Count
            Write-Host ("{0,-6} {1,-11} {2,7}  {3,7}  {4,4}   ({5})" -f $m, $t, $s, $g, $f, $r.Count)
        }
    }
}

$done = Get-DoneBlocks
for ($b = 1; $b -le $schedule.Count; $b++) {
    if ($done -contains $b) { continue }
    $model = $schedule[$b - 1][0]; $target = $schedule[$b - 1][1]
    if ($Only -and $model -ne $Only) { continue }
    if ($OneRound -and $b -gt 6) { continue }
    $port = $ports[$model]
    $task = "put the $target bottle in the box"

    Write-Host ""
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host (" Block {0}/{1}   MODEL {2}   {3} episodes" -f $b, $schedule.Count, $model, $PerBlock) -ForegroundColor Cyan
    Write-Host (" TASK: {0}" -f $task.ToUpper()) -ForegroundColor Yellow
    Write-Host "   leftmost = LEFT side of the camera image = robot's left" -ForegroundColor Yellow
    Write-Host " 1) Put the robot in its usual START pose (it returns here between episodes)."
    Write-Host " 2) Place the 3 bottles and the box as in the training demos."
    Write-Host " 3) Keep a hand near the robot power switch."
    Write-Host "==================================================================" -ForegroundColor Cyan

    $tunnel = Test-NetConnection -ComputerName 127.0.0.1 -Port $port -InformationLevel Quiet -WarningAction SilentlyContinue
    if (-not $tunnel) {
        Write-Host "Port $port is not reachable. Is the SSH tunnel window open? Is the server running?" -ForegroundColor Red
        break
    }
    if ($Score) {
        $ans = Read-Host "Enter = start block,  q = quit"
        if ($ans -eq "q") { break }
    } else {
        for ($c = 5; $c -ge 1; $c--) { Write-Host -NoNewline "`rstarting in $c s  (Ctrl+C = stop) "; Start-Sleep 1 }
        Write-Host ""
    }

    $dsRoot = Join-Path $Root ("block{0:D2}_{1}_{2}" -f $b, $model, $target)
    if (Test-Path $dsRoot) { Remove-Item -Recurse -Force $dsRoot }   # half-finished earlier attempt
    $deployment = "model_" + $model.ToLower()
    lerobot-rollout `
        --strategy.type=episodic `
        --inference.type=remote --inference.endpoint=tcp/127.0.0.1:$port `
        --inference.deployment=$deployment --inference.mode=$Mode `
        --inference.semantics=so101-degrees-gripper-percent-v1 `
        --inference.encoding=jpeg --inference.jpeg_quality=90 $blendArgs `
        --robot.type=so101_follower --robot.port=$Follower --robot.id=$RobotId `
        "--robot.cameras=$cams" "--rename_map=$rename" `
        --dataset.repo_id=local/rollout_eval_ab_block$b "--dataset.root=$dsRoot" --dataset.no_stamp=true `
        "--dataset.single_task=$task" --dataset.num_episodes=$PerBlock `
        --dataset.episode_time_s=$EpisodeSec --dataset.reset_time_s=$ResetSec `
        --dataset.fps=30 --dataset.push_to_hub=false --fps=30
    if ($LASTEXITCODE -ne 0) {
        Write-Host "lerobot-rollout failed (exit $LASTEXITCODE). Block $b not recorded; re-run the script to retry it." -ForegroundColor Red
        break
    }

    if (-not $Score) {
        ("{0},{1},{2},{3},{4},{5}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $b, $model, $target, $PerBlock, "-") |
            Out-File -Append -Encoding ascii $csv
        continue
    }
    Write-Host ""
    Write-Host "Results for block $b (model $model, $target):  s = bottle in box,  g = grasped/lifted but not in box,  f = fail" -ForegroundColor Cyan
    $lines = @()
    for ($e = 1; $e -le $PerBlock; $e++) {
        do { $r = (Read-Host "  episode $e [s/g/f]").Trim().ToLower() } while ($r -notin @("s", "g", "f"))
        $lines += ("{0},{1},{2},{3},{4},{5}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $b, $model, $target, $e, $r)
    }
    $lines | Out-File -Append -Encoding ascii $csv
    Show-Summary
}
if ($Score) { Show-Summary }
Write-Host ""
Write-Host "Results: $csv   (copy it to the server: outputs/real/robot_eval/results.csv)" -ForegroundColor Green
