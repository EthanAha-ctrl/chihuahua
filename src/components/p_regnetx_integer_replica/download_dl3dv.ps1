# DL3DV-10K original videos (one video.mp4 per scene) from the Hugging Face Hub, a random subset
# of scenes up to a byte budget.
#
#   powershell -NoProfile -File download_dl3dv.ps1
#
# DL3DV/DL3DV-ALL-video is gated: accept the terms on its page and set HF_TOKEN (read token).
# The 480P/960P repos hold about 330 sparsely sampled images per scene and are of no use here.
# Scenes are visited in a fixed pseudo-random order (SHA-1 of seed and path) until the budget is
# reached. Sequential, resumable, rate-limited; each file is checked against the SHA-256 the Hub
# reports. Stops on the first failure with the reason in download.log.
param(
    [string]$Root = 'D:\datasets\dl3dv',
    [double]$BudgetGB = 345,
    [string]$Rate = '2800K',
    [string]$Seed = 'chihuahua-p',
    [long]$MinFreeBytes = 150GB,
    [string]$WaitPids = ''
)

$ErrorActionPreference = 'Stop'
$repo = 'DL3DV/DL3DV-ALL-video'
New-Item -ItemType Directory -Force $Root | Out-Null
$log = Join-Path $Root 'download.log'
function Write-Log($m) { "$(Get-Date -Format s) $m" | Add-Content -Encoding utf8 $log }

$token = $env:HF_TOKEN
if (-not $token) { $token = [Environment]::GetEnvironmentVariable('HF_TOKEN', 'User') }
if (-not $token) { $token = [Environment]::GetEnvironmentVariable('HF_TOKEN', 'Machine') }
if (-not $token) { Write-Log 'ERROR HF_TOKEN is not set'; exit 1 }
$auth = "Authorization: Bearer $token"

# Lists one directory, following the Hub's pagination (Link: <...>; rel="next").
function Get-Tree($path) {
    $url = "https://huggingface.co/api/datasets/$repo/tree/main"
    if ($path) { $url += "/$path" }
    $url += '?limit=1000'
    $hdr = Join-Path $Root 'headers.tmp'
    $all = @()
    while ($url) {
        $json = & curl.exe -fsS -H $auth -D $hdr $url
        if ($LASTEXITCODE -ne 0) { Write-Log "ERROR curl exit $LASTEXITCODE listing $path"; exit 1 }
        $parsed = $json | ConvertFrom-Json   # Windows PowerShell emits the array as one object; assigning unrolls it
        $all += @($parsed)
        $url = $null
        $link = Get-Content $hdr | Where-Object { $_ -match '^link:' } | Select-Object -First 1
        if ($link -and $link -match '<([^>]+)>;\s*rel="next"') { $url = $Matches[1] }
    }
    Remove-Item $hdr -ErrorAction SilentlyContinue
    $all
}
$sha1 = [Security.Cryptography.SHA1]::Create()
function Get-Key($s) { -join ($sha1.ComputeHash([Text.Encoding]::UTF8.GetBytes("$Seed/$s")) | ForEach-Object { $_.ToString('x2') }) }

if ($WaitPids) {
    $ids = $WaitPids.Split(',') | ForEach-Object { [int]$_ }
    Write-Log "waiting for processes $WaitPids"
    while (@($ids | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue }).Count) { Start-Sleep -Seconds 60 }
}

$scenesFile = Join-Path $Root 'scenes.txt'
if (-not (Test-Path $scenesFile)) {
    $scenes = foreach ($k in (Get-Tree '' | Where-Object type -eq 'directory')) {
        Get-Tree $k.path | Where-Object type -eq 'directory' | ForEach-Object path
    }
    $scenes | Sort-Object { Get-Key $_ } | Set-Content -Encoding ascii $scenesFile
}
$scenes = @(Get-Content $scenesFile)
$budget = [long]($BudgetGB * 1GB)
$drive = (Get-Item $Root).PSDrive.Name
$manifest = Join-Path $Root 'manifest.csv'
$done = @{}
if (Test-Path $manifest) { Import-Csv $manifest | ForEach-Object { $done[$_.path] = [long]$_.size } } else { 'path,size' | Set-Content -Encoding ascii $manifest }
$total = ($done.Values | Measure-Object -Sum).Sum
Write-Log "start: $($scenes.Count) scenes, budget $BudgetGB GB, $([math]::Round($total / 1GB, 1)) GB already present, rate $Rate"

foreach ($s in $scenes) {
    if ($total -ge $budget) { break }
    if ($done.ContainsKey("$s/video.mp4")) { continue }
    $f = Get-Tree $s | Where-Object { $_.type -eq 'file' -and $_.path -like '*/video.mp4' } | Select-Object -First 1
    if (-not $f) { Write-Log "ERROR $s has no video.mp4"; exit 1 }
    $out = Join-Path $Root ($f.path -replace '/', '\')
    New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
    $free = (Get-PSDrive $drive).Free
    if ($free -lt $MinFreeBytes) { Write-Log "ERROR free space $free below $MinFreeBytes, stopping before $($f.path)"; exit 1 }
    Write-Log "get $($f.path) ($([math]::Round([double]$f.size / 1MB)) MB)"
    & curl.exe -fL -sS -C - --limit-rate $Rate --retry 30 --retry-delay 60 --retry-all-errors -H $auth -o $out "https://huggingface.co/datasets/$repo/resolve/main/$($f.path)"
    if ($LASTEXITCODE -ne 0) { Write-Log "ERROR curl exit $LASTEXITCODE on $($f.path)"; exit 1 }
    if ($f.lfs) {
        $have = (Get-FileHash -Algorithm SHA256 $out).Hash.ToLower()
        if ($have -ne $f.lfs.oid) { Write-Log "ERROR sha256 mismatch on $($f.path) (have $have, want $($f.lfs.oid))"; exit 1 }
    } elseif ((Get-Item $out).Length -ne [long]$f.size) {
        Write-Log "ERROR size mismatch on $($f.path)"; exit 1
    }
    "$($f.path),$($f.size)" | Add-Content -Encoding ascii $manifest
    $done[$f.path] = [long]$f.size
    $total += [long]$f.size
}
if ($total -lt $budget) { Write-Log "ERROR all scenes taken and the budget is not reached"; exit 1 }
Write-Log "done: $([math]::Round($total / 1GB, 1)) GB in $($done.Count) scenes"
