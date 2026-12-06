# Robot laptop setup (Windows 10/11). Run in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\laptop_setup.ps1
# Installs everything under $HOME\CD_Project_2 (no admin rights, no PATH changes):
#   1) RealSense Viewer 2.56.5 (same version as pyrealsense2 in LeRobot)
#   2) uv (project-local)
#   3) LeRobot (same commit as the training server) + venv with feetech, intelrealsense, remote, core_scripts
#   4) camera check
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$CD_ROOT = if ($env:CD_ROOT) { $env:CD_ROOT } else { "$HOME\CD_Project_2" }
$COMMIT  = "45a0756dfda4010eef6c0bfb2a95c5dd23c03fc6"   # LeRobot 0.7.1, same as server
$RS_URL  = "https://github.com/realsenseai/librealsense/releases/download/v2.56.5"

$TOOLS = "$CD_ROOT\.tools"
New-Item -ItemType Directory -Force "$TOOLS\bin", "$TOOLS\realsense" | Out-Null

Write-Host "=== [1/4] RealSense Viewer 2.56.5 ==="
foreach ($f in "Intel.RealSense.Viewer.exe", "rs-enumerate-devices.exe") {
    $dst = "$TOOLS\realsense\$f"
    if (-not (Test-Path $dst)) { Invoke-WebRequest -Uri "$RS_URL/$f" -OutFile $dst }
}

Write-Host "=== [2/4] uv (project-local) ==="
$env:UV_INSTALL_DIR   = "$TOOLS\bin"
$env:UV_NO_MODIFY_PATH = "1"
if (-not (Test-Path "$TOOLS\bin\uv.exe")) {
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
}

# env.ps1: run '. $HOME\CD_Project_2\env.ps1' in each new PowerShell window
@"
`$env:CD_ROOT = "$CD_ROOT"
`$env:PATH = "$TOOLS\bin;$TOOLS\realsense;" + `$env:PATH
`$env:UV_CACHE_DIR = "$CD_ROOT\.cache\uv"
`$env:HF_HOME = "$CD_ROOT\.cache\huggingface"
`$env:UV_NO_MODIFY_PATH = "1"
if (Test-Path "$CD_ROOT\lerobot\.venv\Scripts\Activate.ps1") { . "$CD_ROOT\lerobot\.venv\Scripts\Activate.ps1" }
"@ | Set-Content -Encoding ASCII "$CD_ROOT\env.ps1"
. "$CD_ROOT\env.ps1"

Write-Host "=== [3/4] LeRobot (commit $COMMIT) ==="
if (-not (Test-Path "$CD_ROOT\lerobot\pyproject.toml")) {
    $zip = "$TOOLS\lerobot.zip"
    Invoke-WebRequest -Uri "https://github.com/huggingface/lerobot/archive/$COMMIT.zip" -OutFile $zip
    Expand-Archive -Path $zip -DestinationPath $CD_ROOT -Force
    Rename-Item "$CD_ROOT\lerobot-$COMMIT" "lerobot"
    Remove-Item $zip
}
Push-Location "$CD_ROOT\lerobot"
uv sync --locked --extra remote --extra core_scripts --extra feetech --extra intelrealsense
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "uv sync failed" }
Pop-Location

Write-Host "=== [4/4] Check ==="
@'
from importlib.metadata import version
import pyrealsense2 as rs
print("lerobot", version("lerobot"), "/ pyrealsense2", version("pyrealsense2"))
devs = list(rs.context().devices)
if not devs:
    print("No RealSense camera found. Re-plug the cameras and run: rs-enumerate-devices -s")
for d in devs:
    g = d.get_info
    print(f"{g(rs.camera_info.name):30s} serial={g(rs.camera_info.serial_number)} "
          f"fw={g(rs.camera_info.firmware_version)} usb={g(rs.camera_info.usb_type_descriptor)}")
'@ | Set-Content -Encoding ASCII "$TOOLS\check_cameras.py"
& "$CD_ROOT\lerobot\.venv\Scripts\python.exe" "$TOOLS\check_cameras.py"

Write-Host ""
Write-Host "Done."
Write-Host "  - Each camera should show usb=3.x (2.1 means a USB2 cable/port)."
Write-Host "  - In a new PowerShell window:  . $CD_ROOT\env.ps1"
Write-Host "  - Camera viewer:               $TOOLS\realsense\Intel.RealSense.Viewer.exe"
