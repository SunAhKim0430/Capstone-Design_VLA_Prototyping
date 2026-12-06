# SO-101 robot demo recording (Windows laptop), wraps lerobot-record.
#   powershell -ExecutionPolicy Bypass -File "$HOME\CD_Project_2\scripts\record_robot.ps1" -Follower COM3 -Leader COM4
# Records blocks of episodes. Each block uses one instruction; blocks cycle
# leftmost -> middle -> rightmost based on how many episodes already exist,
# so counts stay balanced across days. All blocks go into ONE LeRobot dataset.
# Keys during lerobot-record: Right arrow = end episode now, Left arrow = redo episode, Esc = stop.
param(
    [Parameter(Mandatory = $true)][string]$Follower,   # e.g. COM3 (from lerobot-find-port)
    [Parameter(Mandatory = $true)][string]$Leader,     # e.g. COM4
    [int]$PerBlock = 5,          # episodes per block (same instruction)
    [int]$Blocks = 3,            # blocks in this run (3 blocks x 5 = 15 episodes)
    [int]$Exposure = 156,        # D435i front, same values as the human videos
    [int]$Gain = 64,
    [int]$WhiteBalance = 6000,
    [int]$EpisodeSec = 20,       # max length; press Right arrow to finish earlier
    [int]$ResetSec = 15,         # time to put the robot back and move the bottles
    [string]$Root = "$HOME\CD_Project_2\data\robot\so101_bottles"
)
$ErrorActionPreference = "Stop"
$CD_ROOT = "$HOME\CD_Project_2"
. "$CD_ROOT\env.ps1"

$targets = @("leftmost", "middle", "rightmost")
$cams = "{ front: {type: intelrealsense, serial_number_or_name: '261822074606', width: 640, height: 480, fps: 30, " +
        "exposure: $Exposure, gain: $Gain, white_balance: $WhiteBalance}, " +
        "wrist: {type: intelrealsense, serial_number_or_name: '262622274938', width: 640, height: 480, fps: 30} }"

function Count-Episodes {
    $info = Join-Path $Root "meta\info.json"
    if (Test-Path $info) { return [int]((Get-Content $info -Raw | ConvertFrom-Json).total_episodes) }
    return 0
}

for ($b = 1; $b -le $Blocks; $b++) {
    $n = Count-Episodes
    $t = $targets[[math]::Floor($n / $PerBlock) % 3]
    $task = "put the $t bottle in the box"
    $resume = if (Test-Path (Join-Path $Root "meta\info.json")) { "true" } else { "false" }

    Write-Host ""
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host (" Block {0}/{1}   episodes so far: {2}" -f $b, $Blocks, $n) -ForegroundColor Cyan
    Write-Host (" NEXT {0} EPISODES:  {1}" -f $PerBlock, $task.ToUpper()) -ForegroundColor Yellow
    Write-Host "   leftmost = LEFT side of the camera image = robot's left" -ForegroundColor Yellow
    Write-Host "==================================================================" -ForegroundColor Cyan
    $ans = Read-Host "Enter = start block,  q = quit"
    if ($ans -eq "q") { break }

    lerobot-record `
        --robot.type=so101_follower --robot.port=$Follower --robot.id=follower `
        "--robot.cameras=$cams" `
        --teleop.type=so101_leader --teleop.port=$Leader --teleop.id=leader `
        --dataset.repo_id=local/so101_bottles "--dataset.root=$Root" --dataset.no_stamp=true `
        "--dataset.single_task=$task" --dataset.num_episodes=$PerBlock `
        --dataset.episode_time_s=$EpisodeSec --dataset.reset_time_s=$ResetSec `
        --dataset.fps=30 --dataset.push_to_hub=false --resume=$resume
    if ($LASTEXITCODE -ne 0) { Write-Host "lerobot-record failed (exit $LASTEXITCODE). Stopping." -ForegroundColor Red; break }
}
Write-Host ("Total episodes in dataset: {0}   ({1})" -f (Count-Episodes), $Root) -ForegroundColor Green
