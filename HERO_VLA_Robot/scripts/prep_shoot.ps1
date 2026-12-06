# Shoot-day prep on the robot laptop (Windows). Run in PowerShell:
#   powershell -ExecutionPolicy Bypass -File "$HOME\CD_Project_2\scripts\prep_shoot.ps1"
# 1) checks files, disk space, cameras (USB 3)  2) opens RealSense Viewer
# 3) after you close the Viewer, prints the record command
$ErrorActionPreference = "Stop"
$CD_ROOT = "$HOME\CD_Project_2"
$PY      = "$CD_ROOT\lerobot\.venv\Scripts\python.exe"
$VIEWER  = "$CD_ROOT\.tools\realsense\Intel.RealSense.Viewer.exe"
$REC     = "$CD_ROOT\scripts\record_human.py"
$FRONT   = "261822074606"   # D435i
$ok = $true

function Check($cond, $msg, $fix) {
    if ($cond) { Write-Host "[ OK ] $msg" -ForegroundColor Green }
    else { Write-Host "[FAIL] $msg  ->  $fix" -ForegroundColor Red; $script:ok = $false }
}

Write-Host "=== 1. Files ==="
Check (Test-Path $PY)     "Python venv"          "run laptop_setup.ps1 again"
Check (Test-Path $VIEWER) "RealSense Viewer"     "run laptop_setup.ps1 again"
Check (Test-Path $REC)    "record_human.py"      "copy it from the runbook into $CD_ROOT\scripts\"

Write-Host "=== 2. Disk ==="
$free = [math]::Round((Get-PSDrive ($CD_ROOT.Substring(0,1))).Free / 1GB, 1)
Check ($free -ge 30) "Free space: $free GB (need 30+)" "free up disk space"

Write-Host "=== 3. Cameras ==="
if (Test-Path $PY) {
    $code = @'
import pyrealsense2 as rs
for d in rs.context().devices:
    g = d.get_info
    print(g(rs.camera_info.name) + "|" + g(rs.camera_info.serial_number) + "|" + g(rs.camera_info.usb_type_descriptor))
'@
    $tmp = "$CD_ROOT\.tools\list_cams.py"
    Set-Content -Encoding ASCII $tmp $code
    $lines = & $PY $tmp 2>&1
    $found = $false
    foreach ($l in $lines) {
        $p = "$l".Split("|")
        if ($p.Count -eq 3) {
            Write-Host ("       {0}  serial={1}  usb={2}" -f $p[0], $p[1], $p[2])
            if ($p[1] -eq $FRONT) { $found = $true; Check ($p[2].StartsWith("3")) "D435i on USB 3" "use a blue/SS USB 3 port or another cable" }
        } else { Write-Host "       $l" }
    }
    Check $found "D435i ($FRONT) connected" "plug it in (close the Viewer if open) and run this again"
}

if (-not $ok) { Write-Host "`nFix the FAIL items above and run again." -ForegroundColor Yellow; exit 1 }

Write-Host "`n=== 4. RealSense Viewer ==="
Write-Host "Aim the camera, set exposure / gain / white balance, pick depth preset."
Write-Host "Write the values down, then CLOSE the Viewer to continue."
Start-Process -FilePath $VIEWER -Wait

Write-Host "`n=== 5. Ready. Paste these lines (put your Viewer values in) ==="
Write-Host 'Set-ExecutionPolicy -Scope Process Bypass -Force'
Write-Host '. "$HOME\CD_Project_2\env.ps1"'
Write-Host 'python "$HOME\CD_Project_2\scripts\record_human.py" --exposure <E> --gain <G> --white-balance <WB> --preset default'
