#!/usr/bin/env pwsh
#Requires -Version 7.6
[CmdletBinding()]
param(
    [ValidateNotNullOrEmpty()]
    [string]$Version
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Invoke-ModuleBuild {
    [CmdletBinding()]
    [OutputType([void])]
    param(
        [Parameter(Mandatory)] [string]$Project,
        [Parameter(Mandatory)] [string]$Output,
        [Parameter(Mandatory)] [string]$ReleaseVersion
    )

    $start = [Diagnostics.ProcessStartInfo]::new('dotnet')
    $start.WorkingDirectory = $PSScriptRoot
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $arguments = @(
        'build', $Project, '-c', 'Release', '--artifacts-path', $Output, '--nologo',
        '-p:RestoreLockedMode=true', "-p:Version=$ReleaseVersion"
    )
    foreach ($argument in $arguments) {
        $start.ArgumentList.Add($argument)
    }

    $process = [Diagnostics.Process]::Start($start)
    try {
        if (-not $process.WaitForExit(300000)) {
            $process.Kill($true)
            throw 'The Release build took longer than five minutes.'
        }
        if ($process.ExitCode -ne 0) {
            throw "dotnet build failed with exit code $($process.ExitCode)"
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
    Invoke-ModuleBuild -Project $project -Output $work.FullName -ReleaseVersion $Version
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

    $zip = [IO.Compression.ZipFile]::Open($temporary, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($part in $files.GetEnumerator()) {
            $entry = $zip.CreateEntry($part.Key)
            $entry.LastWriteTime = [DateTimeOffset]::new(1980, 1, 1, 0, 0, 0, [TimeSpan]::Zero)
            $stream = $entry.Open()
            try {
                $bytes = [IO.File]::ReadAllBytes($part.Value)
                $stream.Write($bytes, 0, $bytes.Length)
            } finally {
                $stream.Dispose()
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
} finally {
    [IO.File]::Delete($temporary)
    [IO.File]::Delete("$temporary.sha256")
    $work.Delete($true)
}

exit 0
