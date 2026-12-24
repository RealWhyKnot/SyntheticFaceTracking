#!/usr/bin/env pwsh
#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Device,
    [string]$DataDir,
    [ValidateRange(1, 3600)]
    [int]$IdleTimeoutS = 30,
    [ValidateRange(1, 500)]
    [int]$PollHz = 120,
    [switch]$ListDevices,
    [switch]$Probe,
    [switch]$Hidden,
    [switch]$Stop,
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function ConvertTo-ProcessArgument {
    [CmdletBinding()]
    [OutputType([string])]
    param([Parameter(Mandatory)] [string]$Value)
    if ($Value -notmatch '[\s"]' -and $Value.Length -gt 0) {
        return $Value
    }

    $escaped = [regex]::Replace($Value, '(\\*)"', '$1$1\"')
    $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
    return '"' + $escaped + '"'
}

function Resolve-DataDirectory {
    [CmdletBinding()]
    [OutputType([string])]
    param([string]$Path)
    if (-not $Path) {
        return Join-Path $PSScriptRoot 'data\sessions'
    }

    $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
    $root = [System.IO.Path]::GetPathRoot($full)
    if ($full.Length -gt $root.Length) {
        $full = $full.TrimEnd('\', '/')
    }

    return $full
}

function Move-OldLog {
    [CmdletBinding()]
    [OutputType([void])]
    param([Parameter(Mandatory)] [string]$Path)
    if (Test-Path -LiteralPath $Path) {
        $previous = [System.IO.Path]::ChangeExtension($Path, '.previous.log')
        [System.IO.File]::Copy($Path, $previous, $true)
        [System.IO.File]::Delete($Path)
    }
}

$project = Join-Path $PSScriptRoot 'src\SyntheticFaceTracking.Recorder\SyntheticFaceTracking.Recorder.csproj'
$binDir = Join-Path $PSScriptRoot 'src\SyntheticFaceTracking.Recorder\bin\Release\net10.0-windows'
$exe = Join-Path $binDir 'SyntheticFaceTracking.Recorder.exe'
$sessions = Resolve-DataDirectory $DataDir

if ($Stop) {
    $null = [System.IO.Directory]::CreateDirectory($sessions)
    [System.IO.File]::WriteAllText((Join-Path $sessions 'STOP.txt'), 'stop')
    Write-Output "Asked the recorder in $sessions to stop. It closes the current session within a second."
    exit 0
}

if ($Rebuild -or -not (Test-Path -LiteralPath $exe)) {
    Write-Output 'Building the recorder...'
    & {
        $ErrorActionPreference = 'Continue'
        dotnet build $project -c Release --nologo -v quiet -p:RestoreLockedMode=true 2>&1 | Out-Host
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Output "dotnet build failed with exit code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
}

if ($ListDevices) {
    & $exe list-devices
    exit $LASTEXITCODE
}

if ($Probe) {
    & $exe probe
    exit $LASTEXITCODE
}

$recordArgs = [string[]]@('record', '--data-dir', $sessions, '--idle-timeout-s', $IdleTimeoutS, '--poll-hz', $PollHz)
if ($Device) {
    $recordArgs = [string[]]($recordArgs + @('--device', $Device))
}

if (-not $Hidden) {
    & $exe @recordArgs
    exit $LASTEXITCODE
}

$null = [System.IO.Directory]::CreateDirectory($sessions)
$dataRoot = Split-Path -Parent $sessions
if (-not $dataRoot) {
    $dataRoot = $sessions
}
$log = Join-Path $dataRoot 'recorder.log'
$errorLog = Join-Path $dataRoot 'recorder.err.log'
$running = @(Get-Process -Name 'SyntheticFaceTracking.Recorder' -ErrorAction SilentlyContinue)
if ($running.Count -gt 0) {
    Write-Output "The recorder is already running (process $($running[0].Id)). Stop it first with -Stop."
    exit 3
}

try {
    Move-OldLog $log
    Move-OldLog $errorLog
} catch [System.IO.IOException] {
    Write-Output "Could not set aside the old log ($($_.Exception.Message)). Is another recorder still writing it?"
    exit 1
}

$quoted = [string[]]@(foreach ($arg in $recordArgs) { ConvertTo-ProcessArgument $arg })
$start = @{
    FilePath               = $exe
    ArgumentList           = $quoted -join ' '
    WindowStyle            = 'Hidden'
    PassThru               = $true
    RedirectStandardOutput = $log
    RedirectStandardError  = $errorLog
}
$process = Start-Process @start
$null = $process.Handle
if ($process.WaitForExit(1500)) {
    Write-Output "The recorder quit right away with exit code $($process.ExitCode)."
    foreach ($file in @($log, $errorLog)) {
        if ((Test-Path -LiteralPath $file) -and (Get-Item -LiteralPath $file).Length -gt 0) {
            Write-Output "--- last lines of $file"
            foreach ($line in @(Get-Content -LiteralPath $file -Tail 20)) {
                Write-Output $line
            }
        }
    }

    exit $(if ($process.ExitCode -ne 0) { $process.ExitCode } else { 1 })
}

Write-Output "Recorder running in the background (process $($process.Id))."
Write-Output "Log: $log (the previous run's log is kept as recorder.previous.log)"
$stopHint = '.\run_recorder.ps1 -Stop'
if ($DataDir) {
    $stopHint = "$stopHint -DataDir $(ConvertTo-ProcessArgument $sessions)"
}

Write-Output "Stop it with: $stopHint"
exit 0
