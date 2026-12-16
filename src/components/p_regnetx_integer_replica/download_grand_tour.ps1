# GrandTour (ANYmal quadruped), the RGB image streams of the chosen cameras for every mission,
# from the Hugging Face Hub (leggedrobotics/grand_tour_dataset, not gated).
#
#   powershell -NoProfile -File download_grand_tour.ps1
#
# For each mission and camera: images/<camera>.tar (JPEG frames) and data/<camera>.tar (timestamps).
# Missions without a data or images directory are skipped and named in download.log.
# Sequential, resumable, rate-limited; each file is checked against the SHA-256 the Hub reports.
# Stops on the first failure with the reason in download.log. -WaitPids delays the start until the
# listed processes have exited, so that it can queue behind another download under one rate cap.
param(
    [string]$Root = 'D:\datasets\grand_tour',
    [string]$Cameras = 'hdr_front,hdr_left,hdr_right',
    [string]$Rate = '2800K',
    [long]$MinFreeBytes = 150GB,
    [string]$WaitPids = ''
)

$ErrorActionPreference = 'Stop'
$repo = 'leggedrobotics/grand_tour_dataset'
New-Item -ItemType Directory -Force $Root | Out-Null
$log = Join-Path $Root 'download.log'
function Write-Log($m) { "$(Get-Date -Format s) $m" | Add-Content -Encoding utf8 $log }
function Get-Tree($path) {
    $url = "https://huggingface.co/api/datasets/$repo/tree/main"
    if ($path) { $url += "/$path" }
    $json = & curl.exe -fsS "$url`?limit=1000"
    if ($LASTEXITCODE -ne 0) { Write-Log "ERROR curl exit $LASTEXITCODE listing $path"; exit 1 }
    $parsed = $json | ConvertFrom-Json   # Windows PowerShell emits the array as one object; assigning unrolls it
    $parsed
}

if ($WaitPids) {
    $ids = $WaitPids.Split(',') | ForEach-Object { [int]$_ }
    Write-Log "waiting for processes $WaitPids"
    while (@($ids | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue }).Count) { Start-Sleep -Seconds 60 }
}

$cams = $Cameras.Split(',')
$missions = @(Get-Tree '' | Where-Object type -eq 'directory' | ForEach-Object path)
$drive = (Get-Item $Root).PSDrive.Name
Write-Log "start: $($missions.Count) missions, cameras $Cameras, rate $Rate"
foreach ($m in $missions) {
    # Some missions hold only point_cloud_maps; they are logged and skipped.
    $subs = @(Get-Tree $m | Where-Object type -eq 'directory' | ForEach-Object { Split-Path $_.path -Leaf })
    $missing = @('data', 'images' | Where-Object { $subs -notcontains $_ })
    if ($missing.Count) { Write-Log "skip $m, no $($missing -join ', ') (has $($subs -join ', '))"; continue }
    foreach ($sub in 'data', 'images') {
        $files = @(Get-Tree "$m/$sub" | Where-Object { $_.type -eq 'file' -and $cams -contains [IO.Path]::GetFileNameWithoutExtension($_.path) })
        if ($files.Count -ne $cams.Count) { Write-Log "ERROR $m/$sub has $($files.Count) of $($cams.Count) camera files"; exit 1 }
        foreach ($f in $files) {
            $out = Join-Path $Root ($f.path -replace '/', '\')
            $ok = "$out.ok"
            if (Test-Path $ok) { continue }
            New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
            $free = (Get-PSDrive $drive).Free
            if ($free -lt $MinFreeBytes) { Write-Log "ERROR free space $free below $MinFreeBytes, stopping before $($f.path)"; exit 1 }
            Write-Log "get $($f.path) ($([math]::Round([double]$f.size / 1MB)) MB)"
            & curl.exe -fL -sS -C - --limit-rate $Rate --retry 30 --retry-delay 60 --retry-all-errors -o $out "https://huggingface.co/datasets/$repo/resolve/main/$($f.path)"
            if ($LASTEXITCODE -ne 0) { Write-Log "ERROR curl exit $LASTEXITCODE on $($f.path)"; exit 1 }
            if ($f.lfs) {
                $have = (Get-FileHash -Algorithm SHA256 $out).Hash.ToLower()
                if ($have -ne $f.lfs.oid) { Write-Log "ERROR sha256 mismatch on $($f.path) (have $have, want $($f.lfs.oid))"; exit 1 }
            } elseif ((Get-Item $out).Length -ne [long]$f.size) {
                Write-Log "ERROR size mismatch on $($f.path)"; exit 1
            }
            New-Item -ItemType File -Force $ok | Out-Null
            Write-Log "ok $($f.path)"
        }
    }
}
Write-Log 'done: all files present'
