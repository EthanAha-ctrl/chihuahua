# LAVIB (4K 60 fps video segments) from the Hugging Face Hub (astergiou/LAVIB, not gated).
#
#   powershell -NoProfile -File download_lavib.ps1
#
# The dataset is one gzip-compressed tar split into 11 parts (lavib00 .. lavib10, 20 GB each).
# The first $Parts parts form a readable prefix of the archive: `tar -xzf` on their concatenation
# extracts every file up to the cut and then reports the truncation. Also fetches annotations/.
# Sequential, resumable, rate-limited; each part is checked against the SHA-256 the Hub reports.
# -WaitPids delays the start until the listed processes have exited (one shared rate cap).
param(
    [string]$Root = 'D:\datasets\lavib',
    [int]$Parts = 1,
    [string]$Rate = '1M',
    [long]$MinFreeBytes = 150GB,
    [string]$WaitPids = ''
)

$ErrorActionPreference = 'Stop'
$repo = 'astergiou/LAVIB'
New-Item -ItemType Directory -Force $Root | Out-Null
$log = Join-Path $Root 'download.log'
function Write-Log($m) { "$(Get-Date -Format s) $m" | Add-Content -Encoding utf8 $log }

if ($WaitPids) {
    $ids = $WaitPids.Split(',') | ForEach-Object { [int]$_ }
    Write-Log "waiting for processes $WaitPids"
    while (@($ids | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue }).Count) { Start-Sleep -Seconds 60 }
}

$json = & curl.exe -fsS "https://huggingface.co/api/datasets/$repo/tree/main?limit=1000&recursive=true"
if ($LASTEXITCODE -ne 0) { Write-Log "ERROR curl exit $LASTEXITCODE listing the repo"; exit 1 }
$tree = $json | ConvertFrom-Json
$wanted = @($tree | Where-Object { $_.type -eq 'file' -and $_.path -like 'annotations/*' })
$wanted += @($tree | Where-Object { $_.type -eq 'file' -and $_.path -match '^lavib\d\d$' } | Sort-Object path | Select-Object -First $Parts)
$drive = (Get-Item $Root).PSDrive.Name

Write-Log "start: $($wanted.Count) files, $Parts archive part(s), rate $Rate"
foreach ($f in $wanted) {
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
Write-Log 'done: all files present'
