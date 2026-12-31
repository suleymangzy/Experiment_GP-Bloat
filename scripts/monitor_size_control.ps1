<#
.SYNOPSIS
    SHM-GP deneyinin salt okunur ilerleme goruntuleyicisi.
.EXAMPLE
    .\scripts\monitor_size_control.ps1
.EXAMPLE
    .\scripts\monitor_size_control.ps1 -Once
#>
[CmdletBinding()]
param(
    [switch]$Once,
    [ValidateRange(1, 3600)]
    [int]$RefreshSeconds = 5,
    [string]$ResultsPath = (Join-Path (Split-Path $PSScriptRoot -Parent) 'results')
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
        Write-Warning "Okunamadi: $Path : $($_.Exception.Message)"
        return ''
    }
}

$datasets = @(
    '547_no2', '294_satellite_image', '1028_SWD', '574_house_16H',
    '197_cpu_act', 'nikuradse_2', '201_pol', 'first_principles_supernovae_zr'
)
$methods = @('SHM-GP', 'DepthLimit', 'DTS', 'Tarpeian', 'PAP', 'alpha-MOGP', 'TS-S', 'DSA')
$logs = Join-Path $ResultsPath 'logs'
$raw = Join-Path $ResultsPath 'raw'

do {
    $eventsText = Read-SharedText (Join-Path $logs 'events.jsonl')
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
            Write-Warning "events.jsonl icinde okunamayan olay: $($_.Exception.Message)"
            continue
        }
        if ($event.dataset -notin $datasets -or
            ($event.method -notin $methods -and $event.method -ne 'RidgeCV') -or
            $event.seed -notin 0..4 -or $null -eq $event.exit_code) {
            $badEvents++
            Write-Warning "events.jsonl icinde beklenmeyen olay: $line"
            continue
        }
        $latest["$($event.dataset)|$($event.method)|$($event.seed)"] = $event
    }

    $successful = @($latest.Values | Where-Object { $_.exit_code -eq 0 })
    $failed = @($latest.Values | Where-Object { $_.exit_code -ne 0 })
    $gpDone = @($successful | Where-Object { $_.method -ne 'RidgeCV' }).Count
    $ridgeDone = @($successful | Where-Object { $_.method -eq 'RidgeCV' }).Count
    $commit = (Read-SharedText (Join-Path $raw 'experiment_commit.txt')).Trim()

    Write-Output ''
    Write-Output ("[{0}] Deney ilerlemesi" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    if ($commit) {
        Write-Output "Kayitli commit: $commit"
    }
    else {
        Write-Warning 'Kayitli deney commit bilgisi bulunamadi.'
    }
    Write-Output "GP: $gpDone/320 | RidgeCV: $ridgeDone/40 | Son denemesi basarisiz: $($failed.Count)"
    foreach ($seed in 0..4) {
        $done = @($successful | Where-Object { $_.seed -eq $seed }).Count
        Write-Output "Tohum $seed`: $done/72"
    }
    if ($badEvents -gt 0) {
        Write-Warning "$badEvents olay sayilamadi; ilerleme toplamlari eksik olabilir."
    }
    foreach ($event in $failed) {
        Write-Output ("Basarisiz: {0} {1} tohum={2} cikis={3}; gunluk={4}" -f
            $event.dataset, $event.method, $event.seed, $event.exit_code, $event.log)
    }

    $runnerText = Read-SharedText (Join-Path $logs 'experiment.log')
    $lastTransition = @($runnerText -split "`r?`n" |
        Where-Object { $_ -match '^(START|END) ' } | Select-Object -Last 1)
    if ($lastTransition.Count -eq 0) {
        Write-Output 'Henuz kosu baslangici veya bitisi kaydedilmedi.'
    }
    else {
        $transition = $lastTransition[0]
        Write-Output "Son olay: $transition"
        $match = [regex]::Match($transition,
            '^START (?<dataset>\S+) (?<method>\S+) seed=(?<seed>\d+) pid=(?<pid>\d+)$')
        if ($match.Success) {
            $pidValue = [int]$match.Groups['pid'].Value
            if (Get-Process -Id $pidValue -ErrorAction SilentlyContinue) {
                Write-Output "Calisan PID: $pidValue"
            }
            else {
                Write-Warning "Son baslatilan PID $pidValue calismiyor; gunlukleri kontrol edin."
            }
            $runDir = Join-Path $raw ('runs\{0}\{1}\seed_{2:D2}' -f
                $match.Groups['dataset'].Value, $match.Groups['method'].Value,
                [int]$match.Groups['seed'].Value)
            if (Test-Path -LiteralPath $runDir -PathType Container) {
                $attempt = Get-ChildItem -LiteralPath $runDir -Filter 'attempt-*.log' -File |
                    Sort-Object LastWriteTime -Descending | Select-Object -First 1
                if ($attempt) {
                    $attemptText = Read-SharedText $attempt.FullName
                    $generation = @($attemptText -split "`r?`n" |
                        Where-Object { $_ -match 'generation \d+/\d+' } | Select-Object -Last 1)
                    if ($generation.Count -gt 0) {
                        Write-Output "Nesil: $($generation[0])"
                    }
                    else {
                        Write-Output 'Nesil ilerlemesi henuz kaydedilmedi.'
                    }
                    Write-Output "Kosu gunlugu: $($attempt.FullName)"
                }
                else {
                    Write-Warning "Kosu gunlugu bulunamadi: $runDir"
                }
            }
            else {
                Write-Warning "Kosu dizini bulunamadi: $runDir"
            }
        }
    }

    $errorPath = Join-Path $logs 'experiment-errors.log'
    if (Test-Path -LiteralPath $errorPath -PathType Leaf) {
        $errorText = Read-SharedText $errorPath
        if (-not [string]::IsNullOrWhiteSpace($errorText)) {
            Write-Output "Hata gunlugunde ciksilar var: $errorPath"
        }
    }
    $statusText = Read-SharedText (Join-Path $logs 'experiment-status.log')
    $statusLine = @($statusText -split "`r?`n" |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -Last 1)
    if ($statusLine.Count -gt 0) {
        Write-Output "Kosu durumu: $($statusLine[0])"
    }

    if (-not $Once) {
        Start-Sleep -Seconds $RefreshSeconds
    }
} while (-not $Once)
