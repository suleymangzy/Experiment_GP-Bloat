<#
.SYNOPSIS
    Read-only progress monitor for the VJM comparison experiment.
.EXAMPLE
    .\scripts\monitor_vjm_comparison.ps1
.EXAMPLE
    .\scripts\monitor_vjm_comparison.ps1 -Once
#>
[CmdletBinding()]
param(
    [switch]$Once,
    [ValidateRange(1, 3600)]
    [int]$RefreshSeconds = 5,
    [string]$ResultsPath = (Join-Path (Split-Path $PSScriptRoot -Parent) 'results\vjm_comparison')
)

function Read-SharedText {
    param([string]$Path)

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return ''
    }
    try {
        $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
        $stream = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open,
            [System.IO.FileAccess]::Read, $share)
        try {
            $reader = New-Object System.IO.StreamReader($stream, [System.Text.Encoding]::UTF8, $true)
            try {
                return $reader.ReadToEnd()
            }
            finally {
                $reader.Dispose()
            }
        }
        finally {
            $stream.Dispose()
        }
    }
    catch [System.IO.IOException] {
        Write-Warning "Could not read $Path : $($_.Exception.Message)"
        return ''
    }
}

$datasets = @(
    '547_no2', '294_satellite_image', '1028_SWD', '574_house_16H',
    '197_cpu_act', 'nikuradse_2', '201_pol', 'first_principles_supernovae_zr'
)
$gpMethods = @(
    'SHM-GP', 'DepthLimit', 'DTS', 'Tarpeian', 'PAP', 'alpha-MOGP',
    'TS-S', 'DSA', 'VJM-GP', 'VJM-GP+Cache'
)
$methods = @($gpMethods) + @('RidgeCV')
$logsPath = Join-Path $ResultsPath 'logs'

do {
    Clear-Host
    $eventsText = Read-SharedText (Join-Path $logsPath 'events.jsonl')
    $latest = @{}
    $badEvents = 0

    foreach ($line in ($eventsText -split "`r?`n")) {
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        try {
            $event = $line | ConvertFrom-Json -ErrorAction Stop
        }
        catch {
            $badEvents++
            continue
        }
        if ($event.dataset -notin $datasets -or $event.method -notin $methods -or
            $event.seed -notin 0..4 -or $null -eq $event.exit_code) {
            $badEvents++
            continue
        }
        $latest["$($event.dataset)|$($event.method)|$($event.seed)"] = $event
    }

    $completed = @($latest.Values)
    $successful = @($completed | Where-Object { $_.exit_code -eq 0 })
    $failed = @($completed | Where-Object { $_.exit_code -ne 0 })
    $gpDone = @($successful | Where-Object { $_.method -in $gpMethods }).Count
    $ridgeDone = @($successful | Where-Object { $_.method -eq 'RidgeCV' }).Count

    Write-Output ("VJM comparison | {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    Write-Output ("Completed successfully: {0}/440 | GP: {1}/400 | RidgeCV: {2}/40 | Failed: {3}" -f
        $successful.Count, $gpDone, $ridgeDone, $failed.Count)
    foreach ($dataset in $datasets) {
        $count = @($successful | Where-Object { $_.dataset -eq $dataset }).Count
        Write-Output ("  {0,-34} {1,2}/55" -f $dataset, $count)
    }

    $runnerLog = Read-SharedText (Join-Path $logsPath 'experiment.log')
    $lastTransition = @($runnerLog -split "`r?`n" |
        Where-Object { $_ -match '^(START|END) ' } | Select-Object -Last 1)
    $lastLine = @($runnerLog -split "`r?`n" |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -Last 1)
    if ($lastTransition.Count -gt 0 -and $lastTransition[0] -match '^START ') {
        Write-Output ("Current run: {0}" -f $lastTransition[0])
    }
    elseif ($lastTransition.Count -gt 0) {
        Write-Output ("Last run: {0}" -f $lastTransition[0])
    }
    if ($lastLine.Count -gt 0) {
        Write-Output ("Latest log line: {0}" -f $lastLine[0])
    }
    foreach ($event in $failed) {
        Write-Output ("FAILED: {0} {1} seed={2} exit={3} log={4}" -f
            $event.dataset, $event.method, $event.seed, $event.exit_code, $event.log)
    }
    if ($badEvents -gt 0) {
        Write-Warning "$badEvents event log entries could not be counted."
    }

    if (-not $Once) {
        Write-Output "`nRefreshing every $RefreshSeconds seconds. Press Ctrl+C to stop."
        Start-Sleep -Seconds $RefreshSeconds
    }
} while (-not $Once)
