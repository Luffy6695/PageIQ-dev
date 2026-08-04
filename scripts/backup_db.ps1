<#
.SYNOPSIS
    Back up the PageIQ PostgreSQL database to a local dump file.

.DESCRIPTION
    Reads DATABASE_URL from .env (or the environment) and runs pg_dump against it, so
    the backup always follows whatever database the app itself is using — there is no
    second copy of the connection details to drift out of date.

    Runs from any machine that can reach the server: pg_dump is a client tool, so this
    needs no SSH and no access to the database host. A newer pg_dump may dump an older
    server (17 -> 16 is fine); the reverse is not supported.

    Custom format (-F c) is used rather than plain SQL because it is compressed and
    lets pg_restore restore selectively — a single table, or schema without data.

    Old dumps beyond -KeepDays are deleted, so the folder does not grow without bound.

.PARAMETER OutDir
    Where to write dumps. Default: var\backups (git-ignored).

.PARAMETER KeepDays
    Delete dumps older than this many days. Default 14.

.EXAMPLE
    .\scripts\backup_db.ps1
    .\scripts\backup_db.ps1 -OutDir D:\db-backups -KeepDays 30
#>
param(
    [string]$OutDir = "var\backups",
    [int]$KeepDays = 14
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

# --- resolve DATABASE_URL: real environment first, then .env -----------------
$dbUrl = $env:DATABASE_URL
if (-not $dbUrl) {
    $envFile = Join-Path $repo ".env"
    if (Test-Path $envFile) {
        $line = Get-Content $envFile | Where-Object { $_ -match '^\s*DATABASE_URL\s*=' } | Select-Object -Last 1
        if ($line) { $dbUrl = ($line -replace '^\s*DATABASE_URL\s*=\s*', '').Trim() }
    }
}
if (-not $dbUrl) {
    Write-Error "DATABASE_URL is not set and no .env entry was found. Nothing to back up."
}
if ($dbUrl -like "sqlite*") {
    Write-Error "DATABASE_URL points at SQLite ($dbUrl). This script backs up PostgreSQL; for SQLite just copy the .db file."
}

# --- parse the URL (postgresql+psycopg://user:pass@host:port/dbname) ---------
if ($dbUrl -notmatch '^[^:]+://([^:]+):([^@]+)@([^:/]+):(\d+)/(.+)$') {
    Write-Error "Could not parse DATABASE_URL. Expected postgresql+psycopg://user:password@host:port/dbname"
}
$pgUser = $Matches[1]
$pgPass = $Matches[2]
$pgHost = $Matches[3]
$pgPort = $Matches[4]
$pgDb   = ($Matches[5] -split '\?')[0]   # drop any ?sslmode=... query string

$pgDump = "C:\Program Files\PostgreSQL\17\bin\pg_dump.exe"
if (-not (Test-Path $pgDump)) {
    $found = Get-Command pg_dump -ErrorAction SilentlyContinue
    if ($found) { $pgDump = $found.Source } else { Write-Error "pg_dump.exe not found. Install the PostgreSQL client tools." }
}

New-Item -ItemType Directory -Force $OutDir | Out-Null
$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
$outFile = Join-Path $OutDir "$($pgDb)_$stamp.dump"

Write-Output "Backing up $pgDb from $pgHost`:$pgPort as $pgUser"
Write-Output "  -> $outFile"

# Password via PGPASSWORD so it never appears in the process command line.
$env:PGPASSWORD = $pgPass
try {
    & $pgDump --host=$pgHost --port=$pgPort --username=$pgUser --dbname=$pgDb `
              --format=custom --no-owner --no-privileges --file=$outFile
    if ($LASTEXITCODE -ne 0) { Write-Error "pg_dump failed with exit code $LASTEXITCODE" }
}
finally {
    Remove-Item Env:\PGPASSWORD -ErrorAction SilentlyContinue
}

$size = [math]::Round((Get-Item $outFile).Length / 1KB, 1)
Write-Output "OK - wrote $size KB"

# --- retention ---------------------------------------------------------------
$cutoff = (Get-Date).AddDays(-$KeepDays)
$old = Get-ChildItem $OutDir -Filter "*.dump" | Where-Object { $_.LastWriteTime -lt $cutoff }
if ($old) {
    $old | Remove-Item -Force
    Write-Output "Removed $($old.Count) dump(s) older than $KeepDays days"
}

Write-Output ""
Write-Output "Dumps on disk:"
Get-ChildItem $OutDir -Filter "*.dump" | Sort-Object LastWriteTime -Descending |
    Select-Object -First 5 Name, @{n='KB';e={[math]::Round($_.Length/1KB,1)}}, LastWriteTime |
    Format-Table -AutoSize
