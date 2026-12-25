#!/usr/bin/env pwsh
#Requires -Version 7.6
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $ModulePayload,

    [Parameter(Mandatory)]
    [string] $UpdaterBinary,

    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string] $Version,

    [Parameter(Mandatory)]
    [string] $OutFile,

    [string] $MakeNsis = (Join-Path -Path ${env:ProgramFiles(x86)} -ChildPath 'NSIS\makensis.exe')
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Invoke-MakeNsis {
    [CmdletBinding()]
    [OutputType([void])]
    param(
        [Parameter(Mandatory)] [string] $Executable,
        [Parameter(Mandatory)] [string[]] $Arguments
    )

    $start = [Diagnostics.ProcessStartInfo]::new($Executable)
    $start.WorkingDirectory = $PSScriptRoot
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    foreach ($argument in $Arguments) {
        $start.ArgumentList.Add($argument)
    }

    $process = [Diagnostics.Process]::Start($start)
    try {
        if (-not $process.WaitForExit(300000)) {
            $process.Kill($true)
            throw 'makensis took longer than five minutes.'
        }
        if ($process.ExitCode -ne 0) {
            throw "makensis failed with exit code $($process.ExitCode)."
        }
    } finally {
        $process.Dispose()
    }
}

$moduleRoot = (Resolve-Path -LiteralPath $ModulePayload).Path.TrimEnd('\', '/')
$updaterPath = (Resolve-Path -LiteralPath $UpdaterBinary).Path
foreach ($required in @('SyntheticFaceTracking.dll', 'module.json')) {
    if (-not (Test-Path -LiteralPath (Join-Path $moduleRoot $required) -PathType Leaf)) {
        throw "Module payload '$moduleRoot' is missing '$required'."
    }
}
if (-not (Test-Path -LiteralPath $updaterPath -PathType Leaf)) {
    throw "Updater binary not found at '$updaterPath'."
}
if (-not (Test-Path -LiteralPath $MakeNsis -PathType Leaf)) {
    throw "makensis not found at '$MakeNsis' (install NSIS 3 from https://nsis.sourceforge.io)."
}

$manifest = [IO.File]::ReadAllText((Join-Path $moduleRoot 'module.json')) | ConvertFrom-Json
$moduleId = [string]$manifest.ModuleId
if ([guid]$moduleId -eq [guid]::Empty) {
    throw 'module.json has an empty ModuleId.'
}

$channel = if ($Version.EndsWith('-beta', [StringComparison]::OrdinalIgnoreCase)) { 'beta' } else { 'stable' }
$rawParts = @(foreach ($part in ($Version -split '[^0-9]+')) {
        if ($part -ne '') {
            [string][Math]::Min([int64]$part, 65535)
        }
    })
$viParts = @(foreach ($index in 0..3) {
        if ($index -lt $rawParts.Count) {
            $rawParts[$index]
        } else {
            '0'
        }
    })
$viVersion = $viParts -join '.'

$outPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutFile)
$outParent = Split-Path -Parent $outPath
$null = [IO.Directory]::CreateDirectory($outParent)
$licensePath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\LICENSE')).Path
$iconPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'icon.ico')).Path
$nsiPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'installer.nsi')).Path

$work = [IO.Directory]::CreateTempSubdirectory()
try {
    $appStage = [IO.Directory]::CreateDirectory((Join-Path $work.FullName 'app')).FullName
    Copy-Item -LiteralPath $updaterPath -Destination (Join-Path $appStage 'SyntheticFaceTracking.Updater.exe')

    $lines = [Collections.Generic.List[string]]::new()
    $files = @(Get-ChildItem -LiteralPath $moduleRoot -File -Recurse -Force | Sort-Object -Property FullName)
    foreach ($file in $files) {
        $relative = $file.FullName.Substring($moduleRoot.Length + 1).Replace('$', '$$')
        $lines.Add('Delete "$ModuleDir\' + $relative + '"')
    }
    $dirs = @(Get-ChildItem -LiteralPath $moduleRoot -Directory -Recurse -Force |
            Sort-Object -Property { $_.FullName.Length } -Descending)
    foreach ($dir in $dirs) {
        $relative = $dir.FullName.Substring($moduleRoot.Length + 1).Replace('$', '$$')
        $lines.Add('RMDir "$ModuleDir\' + $relative + '"')
    }
    $fileListPath = Join-Path $work.FullName 'uninstall-module-files.nsh'
    [IO.File]::WriteAllLines($fileListPath, $lines.ToArray(), [Text.UTF8Encoding]::new($false))

    $tempSetup = Join-Path $outParent ([IO.Path]::GetRandomFileName() + '.exe')
    try {
        $argsList = @(
            '/V2',
            '/WX',
            "/DVERSION=$Version",
            "/DVIVERSION=$viVersion",
            "/DCHANNEL=$channel",
            "/DMODULEID=$moduleId",
            "/DAPP_PAYLOAD=$appStage",
            "/DMODULE_PAYLOAD=$moduleRoot",
            "/DMODULE_FILELIST=$fileListPath",
            "/DLICENSEFILE=$licensePath",
            "/DICON=$iconPath",
            "/DOUTFILE=$tempSetup",
            $nsiPath
        )
        Invoke-MakeNsis -Executable $MakeNsis -Arguments $argsList
        $hash = (Get-FileHash -LiteralPath $tempSetup -Algorithm SHA256).Hash.ToLowerInvariant()
        $fileName = [IO.Path]::GetFileName($outPath)
        [IO.File]::WriteAllText("$tempSetup.sha256", "$hash  $fileName`n")
        [IO.File]::Move($tempSetup, $outPath, $true)
        [IO.File]::Move("$tempSetup.sha256", "$outPath.sha256", $true)
        Write-Host "Built $outPath`nSHA256 $hash"
    } finally {
        if (Test-Path -LiteralPath $tempSetup -PathType Leaf) {
            [IO.File]::Delete($tempSetup)
        }
        if (Test-Path -LiteralPath "$tempSetup.sha256" -PathType Leaf) {
            [IO.File]::Delete("$tempSetup.sha256")
        }
    }
} finally {
    if (Test-Path -LiteralPath $work.FullName) {
        $work.Delete($true)
    }
}

exit 0
