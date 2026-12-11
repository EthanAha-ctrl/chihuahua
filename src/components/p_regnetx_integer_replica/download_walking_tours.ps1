# Walking Tours++ (58 videos, includes the 10 of the original Walking Tours) from YouTube, a 5% sample.
#
#   powershell -NoProfile -File download_walking_tours.ps1
#
# Needs yt-dlp (winget install yt-dlp.yt-dlp) and ffmpeg. Video only, 1920x1080 at 60 fps, H.264.
# No lower format is accepted: a video without that stream is logged as ERROR and skipped, and the
# run ends with a failure count. One continuous section of $Seconds per video, starting $Offset
# after start_trim_s, fetched by ffmpeg at $ReadRate times real time (about 1.2 MB/s at 1.5).
param(
    [string]$Root = 'D:\datasets\walking_tours',
    [int]$Seconds = 300,
    [int]$Offset = 600,
    [double]$ReadRate = 1.5
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Root | Out-Null
$log = Join-Path $Root 'download.log'
function Write-Log($m) { "$(Get-Date -Format s) $m" | Add-Content -Encoding utf8 $log }

$ytdlp = (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter yt-dlp.exe | Select-Object -First 1).FullName
if (-not $ytdlp) { Write-Log 'ERROR yt-dlp.exe not found'; exit 1 }

$list = Join-Path $Root 'wt_videos.csv'
if (-not (Test-Path $list)) {
    & curl.exe -fsSL -o $list 'https://huggingface.co/datasets/FunAILab/WalkingToursPP/resolve/main/wt_videos.csv'
    if ($LASTEXITCODE -ne 0) { Write-Log "ERROR curl exit $LASTEXITCODE on wt_videos.csv"; exit 1 }
}

$rows = Import-Csv $list
Write-Log "start: $($rows.Count) videos, $Seconds s each from start_trim_s + $Offset, readrate $ReadRate"
$failed = 0
foreach ($r in $rows) {
    $a = [int]$r.start_trim_s + $Offset
    $b = $a + $Seconds
    $stem = "$($r.video)_$($r.youtube_id)_${a}_${b}"
    $ok = Join-Path $Root "videos\$stem.ok"
    if (Test-Path $ok) { continue }
    Write-Log "get $stem"
    $ErrorActionPreference = 'Continue'
    & $ytdlp --no-playlist --retries 30 --force-overwrites `
        -f 'bv*[height=1080][fps>50][vcodec^=avc1]' `
        --download-sections "*$a-$b" --downloader-args "ffmpeg_i:-readrate $ReadRate" `
        -o (Join-Path $Root "videos\$stem.%(ext)s") `
        "https://www.youtube.com/watch?v=$($r.youtube_id)" *>> (Join-Path $Root 'yt-dlp.out')
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { Write-Log "ERROR yt-dlp exit $code on $stem"; $failed++; continue }
    New-Item -ItemType File -Force $ok | Out-Null
    Write-Log "ok $stem"
}
Write-Log "done: $failed of $($rows.Count) failed"
if ($failed) { exit 1 }
