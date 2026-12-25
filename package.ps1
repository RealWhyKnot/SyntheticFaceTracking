#!/usr/bin/env pwsh
#Requires -Version 7.6
[CmdletBinding()]
param(
    [ValidateNotNullOrEmpty()]
    [string]$Version,

    [switch]$Installer,

    [string]$MakeNsis = (Join-Path -Path ${env:ProgramFiles(x86)} -ChildPath 'NSIS\makensis.exe')
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Invoke-DotnetProcess {
    [CmdletBinding()]
    [OutputType([void])]
    param(
        [Parameter(Mandatory)] [string[]]$Arguments,
        [Parameter(Mandatory)] [string]$Label
    )

    $start = [Diagnostics.ProcessStartInfo]::new('dotnet')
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
            throw "The $Label took longer than five minutes."
        }
        if ($process.ExitCode -ne 0) {
            throw "dotnet $Label failed with exit code $($process.ExitCode)"
        }
    } finally {
        $process.Dispose()
    }
}

$project = Join-Path $PSScriptRoot 'src/SyntheticFaceTracking.FaceModule'
$manifest = [IO.File]::ReadAllText((Join-Path $project 'module.json')) | ConvertFrom-Json
if (-not $Version) {
    $Version = $manifest.Version
}
if ($Version -cnotmatch '\A[0-9]+(?:\.[0-9]+){2,3}(?:-beta)?\z') {
    throw 'Use a three- or four-part version such as 1.1.0 or 2026.12.24.0-beta.'
}

$number = $Version -creplace '-beta$', ''
if ([version]::Parse($number).ToString() -cne $number) {
    throw 'Remove leading zeroes from the version.'
}
if ($manifest.DllFileName -cne 'SyntheticFaceTracking.dll' -or [guid]$manifest.ModuleId -eq [guid]::Empty) {
    throw 'Check the module ID and DLL name in module.json.'
}

$build = [IO.Directory]::CreateDirectory((Join-Path $PSScriptRoot 'build')).FullName
$name = "SyntheticFaceTracking-$Version.zip"
$path = Join-Path $build $name
$temporary = Join-Path $build ([IO.Path]::GetRandomFileName())
$work = [IO.Directory]::CreateTempSubdirectory()
try {
    $moduleArgs = @(
        'build', $project, '-c', 'Release', '--artifacts-path', $work.FullName, '--nologo',
        '-p:RestoreLockedMode=true', "-p:Version=$Version"
    )
    Invoke-DotnetProcess -Arguments $moduleArgs -Label 'Release build'

    $bin = Join-Path $work.FullName 'bin/SyntheticFaceTracking.FaceModule/release'
    $dll = Join-Path $bin $manifest.DllFileName
    $assembly = [Reflection.AssemblyName]::GetAssemblyName($dll)
    if ($assembly.Version.ToString($number.Split('.').Length) -cne $number) {
        throw 'The assembly version does not match the module version.'
    }

    $manifest.Version = $number
    $metadata = Join-Path $bin 'module.json'
    $json = ($manifest | ConvertTo-Json -Depth 5).Replace("`r`n", "`n")
    [IO.File]::WriteAllText($metadata, "$json`n")
    $files = [ordered]@{
        'SyntheticFaceTracking.dll' = $dll
        'module.json'               = $metadata
    }
    $extras = @(
        'LICENSE', 'docs/credits.md', 'docs/guide.md', 'docs/privacy.md', 'settings.example.json',
        'licenses/Apache-2.0.txt', 'licenses/NAudio.txt', 'licenses/VirtualDesktop.txt'
    )
    foreach ($file in $extras) {
        $files[$file] = Join-Path $PSScriptRoot $file
    }

    $stageModule = [IO.Directory]::CreateDirectory((Join-Path $work.FullName 'module-payload')).FullName
    $zip = [IO.Compression.ZipFile]::Open($temporary, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($part in $files.GetEnumerator()) {
            $bytes = [IO.File]::ReadAllBytes($part.Value)
            $entry = $zip.CreateEntry($part.Key)
            $entry.LastWriteTime = [DateTimeOffset]::new(1980, 1, 1, 0, 0, 0, [TimeSpan]::Zero)
            $stream = $entry.Open()
            try {
                $stream.Write($bytes, 0, $bytes.Length)
            } finally {
                $stream.Dispose()
            }

            if ($Installer) {
                $destPath = Join-Path $stageModule ($part.Key.Replace('/', '\'))
                $null = [IO.Directory]::CreateDirectory((Split-Path -Parent $destPath))
                [IO.File]::WriteAllBytes($destPath, $bytes)
            }
        }
    } finally {
        $zip.Dispose()
    }

    $hash = (Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash.ToLowerInvariant()
    [IO.File]::WriteAllText("$temporary.sha256", "$hash  $name`n")
    [IO.File]::Move($temporary, $path, $true)
    [IO.File]::Move("$temporary.sha256", "$path.sha256", $true)
    Write-Output "$path`nSHA256 $hash"

    if ($Installer) {
        $updaterProject = Join-Path $PSScriptRoot 'src/SyntheticFaceTracking.Updater'
        $updaterOut = [IO.Directory]::CreateDirectory((Join-Path $work.FullName 'updater-publish')).FullName
        $publishArgs = @(
            'publish', $updaterProject, '-c', 'Release', '-r', 'win-x64',
            '--artifacts-path', $work.FullName, '-o', $updaterOut, '--nologo',
            '-p:RestoreLockedMode=true', "-p:Version=$Version"
        )
        Invoke-DotnetProcess -Arguments $publishArgs -Label 'Updater NativeAOT publish'

        $updaterExe = Join-Path $updaterOut 'SyntheticFaceTracking.Updater.exe'
        if (-not (Test-Path -LiteralPath $updaterExe -PathType Leaf)) {
            throw "Updater publish did not write '$updaterExe'."
        }

        $setupOut = Join-Path $build "SyntheticFaceTracking-Setup-$Version.exe"
        $buildInstaller = Join-Path $PSScriptRoot 'installer/build.ps1'
        $installerArgs = @{
            ModulePayload = $stageModule
            UpdaterBinary = $updaterExe
            Version       = $Version
            OutFile       = $setupOut
            MakeNsis      = $MakeNsis
        }
        $global:LASTEXITCODE = 0
        & $buildInstaller @installerArgs
        if ($LASTEXITCODE -ne 0) {
            throw "installer/build.ps1 failed with exit code $LASTEXITCODE"
        }
    }
} finally {
    if (Test-Path -LiteralPath $temporary -PathType Leaf) {
        [IO.File]::Delete($temporary)
    }
    if (Test-Path -LiteralPath "$temporary.sha256" -PathType Leaf) {
        [IO.File]::Delete("$temporary.sha256")
    }
    $work.Delete($true)
}

exit 0
