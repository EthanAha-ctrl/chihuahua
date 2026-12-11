# Egocentric-10K / Egocentric-100K (Build AI; factory workers, head-mounted, 30 fps) from the
# Hugging Face Hub, a subset spread uniformly over workers, up to a byte budget.
#
#   powershell -NoProfile -File download_egocentric.ps1 -Repo builddotai/Egocentric-10K  -Root D:\datasets\egocentric_10k  -BudgetGB 700
#   powershell -NoProfile -File download_egocentric.ps1 -Repo builddotai/Egocentric-100K -Root D:\datasets\egocentric_100k -BudgetGB 120
#
# Both repos are gated: accept the terms on the dataset page and set HF_TOKEN (read token).
# Workers are visited in a fixed pseudo-random order (SHA-1 of seed and path). Round r takes the
# r-th tar of each worker, with the worker's json files; the run ends when the budget is reached.
# Sequential, resumable, rate-limited; each file is checked against the SHA-256 the Hub reports.
# Stops on the first failure with the reason in download.log.
param(
    [Parameter(Mandatory = $true)][string]$Repo,
    [Parameter(Mandatory = $true)][string]$Root,
    [Parameter(Mandatory = $true)][double]$BudgetGB,
    [string]$Rate = '3M',
    [string]$Seed = 'chihuahua-p',
    [long]$MinFreeBytes = 150GB,
    [string]$WaitPids = ''
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Root | Out-Null
$log = Join-Path $Root 'download.log'
function Write-Log($m) { "$(Get-Date -Format s) $m" | Add-Content -Encoding utf8 $log }

$token = $env:HF_TOKEN
if (-not $token) { $token = [Environment]::GetEnvironmentVariable('HF_TOKEN', 'User') }
if (-not $token) { $token = [Environment]::GetEnvironmentVariable('HF_TOKEN', 'Machine') }
if (-not $token) { Write-Log 'ERROR HF_TOKEN is not set'; exit 1 }
$auth = "Authorization: Bearer $token"

function Get-Tree($path) {
    $url = "https://huggingface.co/api/datasets/$Repo/tree/main"
    if ($path) { $url += "/$path" }
    $json = & curl.exe -fsS -H $auth "$url`?limit=1000"
    if ($LASTEXITCODE -ne 0) { Write-Log "ERROR curl exit $LASTEXITCODE listing $path"; exit 1 }
    $parsed = $json | ConvertFrom-Json   # Windows PowerShell emits the array as one object; assigning unrolls it
    $items = @($parsed)
    if ($items.Count -ge 1000) { Write-Log "ERROR $path has 1000 or more entries, listing would be truncated"; exit 1 }
    $items
}
$sha1 = [Security.Cryptography.SHA1]::Create()
function Get-Key($s) { -join ($sha1.ComputeHash([Text.Encoding]::UTF8.GetBytes("$Seed/$s")) | ForEach-Object { $_.ToString('x2') }) }

if ($WaitPids) {
    $ids = $WaitPids.Split(',') | ForEach-Object { [int]$_ }
    Write-Log "waiting for processes $WaitPids"
    while (@($ids | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue }).Count) { Start-Sleep -Seconds 60 }
}

# Worker directories: <factory>/<worker> or <factory>/workers/<worker>.
$workersFile = Join-Path $Root 'workers.txt'
if (-not (Test-Path $workersFile)) {
    $workers = foreach ($f in (Get-Tree '' | Where-Object type -eq 'directory')) {
        $kids = @(Get-Tree $f.path | Where-Object type -eq 'directory')
        if ($kids.Count -eq 1 -and $kids[0].path -like '*/workers') { $kids = @(Get-Tree $kids[0].path | Where-Object type -eq 'directory') }
        $kids | ForEach-Object path
    }
    $workers | Sort-Object { Get-Key $_ } | Set-Content -Encoding ascii $workersFile
}
$workers = @(Get-Content $workersFile)
$budget = [long]($BudgetGB * 1GB)
$drive = (Get-Item $Root).PSDrive.Name
$manifest = Join-Path $Root 'manifest.csv'
$done = @{}
if (Test-Path $manifest) { Import-Csv $manifest | ForEach-Object { $done[$_.path] = [long]$_.size } } else { 'path,size' | Set-Content -Encoding ascii $manifest }
$total = ($done.Values | Measure-Object -Sum).Sum
Write-Log "start: $Repo, $($workers.Count) workers, budget $BudgetGB GB, $([math]::Round($total / 1GB, 1)) GB already present, rate $Rate"

for ($round = 0; $total -lt $budget; $round++) {
    $took = 0
    foreach ($w in $workers) {
        if ($total -ge $budget) { break }
        $files = @(Get-Tree $w | Where-Object type -eq 'file')
        $tars = @($files | Where-Object { $_.path -like '*.tar' } | Sort-Object path)
        if ($round -ge $tars.Count) { continue }
        $took++
        $want = @($tars[$round])
        if ($round -eq 0) { $want += @($files | Where-Object { $_.path -like '*.json' }) }
        foreach ($f in $want) {
            if ($done.ContainsKey($f.path)) { continue }
            $out = Join-Path $Root ($f.path -replace '/', '\')
            New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
            $free = (Get-PSDrive $drive).Free
            if ($free -lt $MinFreeBytes) { Write-Log "ERROR free space $free below $MinFreeBytes, stopping before $($f.path)"; exit 1 }
            Write-Log "get $($f.path) ($([math]::Round([double]$f.size / 1MB)) MB)"
            & curl.exe -fL -sS -C - --limit-rate $Rate --retry 30 --retry-delay 60 --retry-all-errors -H $auth -o $out "https://huggingface.co/datasets/$Repo/resolve/main/$($f.path)"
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
    }
    if ($took -eq 0 -and $total -lt $budget) { Write-Log "ERROR no worker has a tar number $round`: the repo is smaller than the budget"; exit 1 }
}
Write-Log "done: $([math]::Round($total / 1GB, 1)) GB in $($done.Count) files"
