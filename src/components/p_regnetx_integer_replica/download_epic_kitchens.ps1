# EPIC-KITCHENS-100 full-length videos from the University of Bristol server, a per-participant subset.
#
#   powershell -NoProfile -File download_epic_kitchens.ps1
#
# Without -Worker the script fetches the video lists, writes subset.txt and starts $Workers hidden
# worker processes (the server gives about 0.8 MB/s per connection; total rate is Workers x Rate).
# Each worker is sequential and resumable, verifies the official MD5, and stops on the first
# failure with the reason in download.<k>.log. Re-running continues where it stopped.
#
# Subset rule: per participant, shortest recordings first, until $Cap5994 seconds of 59.94 fps
# video and $Cap50 seconds of 50 fps video (the extension) are reached. An existing subset.txt is kept.
param(
    [string]$Root = 'D:\datasets\epic_kitchens_100',
    [int]$Workers = 4,
    [string]$Rate = '750K',
    [int]$Cap5994 = 230,
    [int]$Cap50 = 280,
    [long]$MinFreeBytes = 150GB,
    [int]$Worker = -1
)

$ErrorActionPreference = 'Stop'
$base55 = 'https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d'
$base100 = 'https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m'
$lists = @{
    'epic_55_splits.csv'      = 'https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-download-scripts/master/data/epic_55_splits.csv'
    'md5.csv'                 = 'https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-download-scripts/master/data/md5.csv'
    'EPIC_100_video_info.csv' = 'https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-100-annotations/master/EPIC_100_video_info.csv'
}

function Select-Shortest($rows, $capSec) {
    $rows | Group-Object { $_.video_id.Split('_')[0] } | ForEach-Object {
        $acc = 0
        foreach ($r in ($_.Group | Sort-Object { [double]$_.duration })) {
            if ($acc -ge $capSec) { break }
            $r
            $acc += [double]$r.duration
        }
    }
}

if ($Worker -lt 0) {
    New-Item -ItemType Directory -Force $Root | Out-Null
    foreach ($name in $lists.Keys) {
        $path = Join-Path $Root $name
        if (-not (Test-Path $path)) {
            & curl.exe -fsSL -o $path $lists[$name]
            if ($LASTEXITCODE -ne 0) { throw "curl exit $LASTEXITCODE on $($lists[$name])" }
        }
    }
    $subset = Join-Path $Root 'subset.txt'
    if (-not (Test-Path $subset)) {
        $info = Import-Csv (Join-Path $Root 'EPIC_100_video_info.csv')
        $a = @(Select-Shortest ($info | Where-Object { $_.video_id.Split('_')[1].Length -eq 2 -and [math]::Abs([double]$_.fps - 59.94) -lt 0.01 }) $Cap5994)
        $b = @(Select-Shortest ($info | Where-Object { $_.video_id.Split('_')[1].Length -eq 3 }) $Cap50)
        ($a + $b).video_id | Set-Content -Encoding ascii $subset
        "subset: $($a.Count) videos at 59.94 fps, $($b.Count) at 50 fps"
    }
    $ids = 0..($Workers - 1) | ForEach-Object {
        (Start-Process powershell.exe -WindowStyle Hidden -PassThru -ArgumentList '-NoProfile', '-File', $PSCommandPath,
            '-Root', $Root, '-Workers', $Workers, '-Rate', $Rate, '-MinFreeBytes', $MinFreeBytes, '-Worker', $_).Id
    }
    $ids -join ',' | Set-Content -Encoding ascii (Join-Path $Root 'download.pids')
    "workers: $($ids -join ','); logs: $Root\download.<k>.log"
    exit 0
}

$log = Join-Path $Root "download.$Worker.log"
function Write-Log($m) { "$(Get-Date -Format s) $m" | Add-Content -Encoding utf8 $log }

$split = @{}
Import-Csv (Join-Path $Root 'epic_55_splits.csv') | ForEach-Object { $split[$_.video_id] = $_.split }
$md5 = @{}
Import-Csv (Join-Path $Root 'md5.csv') | ForEach-Object { $md5[$_.file_remote_path] = $_.md5 }
$keep = @{}
Get-Content (Join-Path $Root 'subset.txt') | ForEach-Object { $keep[$_.Trim()] = $true }

$all = @(Import-Csv (Join-Path $Root 'EPIC_100_video_info.csv') |
    Where-Object { $keep.ContainsKey($_.video_id) } |
    Sort-Object @{ Expression = { $_.video_id.Split('_')[1].Length } }, video_id)
if ($all.Count -ne $keep.Count) { Write-Log "ERROR subset.txt has $($keep.Count) ids, $($all.Count) found in video info"; exit 1 }
$videos = @(for ($i = $Worker; $i -lt $all.Count; $i += $Workers) { $all[$i] })
$drive = (Get-Item $Root).PSDrive.Name

Write-Log "start: worker $Worker of $Workers, $($videos.Count) videos, rate $Rate"
foreach ($v in $videos) {
    $id = $v.video_id
    $p = $id.Split('_')[0]
    if ($id.Split('_')[1].Length -eq 3) {
        $remote = "$p/videos/$id.MP4"
        $url = "$base100/$remote"
    } else {
        if (-not $split.ContainsKey($id)) { Write-Log "ERROR $id has no split entry"; exit 1 }
        $remote = "videos/$($split[$id])/$p/$id.MP4"
        $url = "$base55/$remote"
    }
    $dir = Join-Path $Root "videos\$p"
    $out = Join-Path $dir "$id.MP4"
    $ok = "$out.ok"
    if (Test-Path $ok) { continue }
    New-Item -ItemType Directory -Force $dir | Out-Null

    $free = (Get-PSDrive $drive).Free
    if ($free -lt $MinFreeBytes) { Write-Log "ERROR free space $free below $MinFreeBytes, stopping before $id"; exit 1 }

    $want = $md5[$remote]
    $have = $null
    if ((Test-Path $out) -and $want) { $have = (Get-FileHash -Algorithm MD5 $out).Hash.ToLower() }
    if (-not ($want -and $have -eq $want)) {
        Write-Log "get $id ($($v.fps) fps)"
        & curl.exe -fL -sS -C - --limit-rate $Rate --retry 30 --retry-delay 60 --retry-all-errors -o $out $url
        if ($LASTEXITCODE -ne 0) { Write-Log "ERROR curl exit $LASTEXITCODE on $url"; exit 1 }
        if ($want) { $have = (Get-FileHash -Algorithm MD5 $out).Hash.ToLower() }
    }
    if ($want) {
        if ($have -ne $want) { Write-Log "ERROR md5 mismatch on $id (have $have, want $want)"; exit 1 }
        Write-Log "ok $id md5 verified"
    } else {
        Write-Log "ok $id (no md5 entry for $remote, not verified)"
    }
    New-Item -ItemType File -Force $ok | Out-Null
}
Write-Log 'done: all videos present'
