#!/usr/bin/env pwsh
#Requires -Version 7.6
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $Setup,

    [Parameter(Mandatory)]
    [string] $ModuleContents,

    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string] $Version
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Assert-Condition {
    [CmdletBinding()]
    [OutputType([void])]
    param(
        [Parameter(Mandatory)] [bool] $Condition,
        [Parameter(Mandatory)] [string] $Message
    )

    if ($Condition) {
        Write-Host "ok   $Message"
    } else {
        $script:failures.Add($Message)
        Write-Host "FAIL $Message"
    }
}

function Invoke-ProcessChecked {
    [CmdletBinding()]
    [OutputType([int])]
    param(
        [Parameter(Mandatory)] [string] $FilePath,
        [Parameter(Mandatory)] [string] $Arguments,
        [int] $TimeoutSeconds = 180
    )

    $start = [Diagnostics.ProcessStartInfo]::new($FilePath)
    $start.Arguments = $Arguments
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $process = [Diagnostics.Process]::Start($start)
    try {
        if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
            $process.Kill($true)
            return -1
        }
        return $process.ExitCode
    } finally {
        $process.Dispose()
    }
}

function Invoke-ConsoleOutput {
    [CmdletBinding()]
    [OutputType([hashtable])]
    param(
        [Parameter(Mandatory)] [string] $FilePath,
        [Parameter(Mandatory)] [string[]] $Arguments
    )

    $start = [Diagnostics.ProcessStartInfo]::new($FilePath)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($arg in $Arguments) {
        $start.ArgumentList.Add($arg)
    }

    $process = [Diagnostics.Process]::Start($start)
    try {
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit(30000)) {
            $process.Kill($true)
            return @{ ExitCode = -1; Output = '' }
        }
        $wait = [TimeSpan]::FromSeconds(10)
        $text = $stdoutTask.WaitAsync($wait).GetAwaiter().GetResult()
        $text += $stderrTask.WaitAsync($wait).GetAwaiter().GetResult()
        return @{ ExitCode = $process.ExitCode; Output = $text }
    } finally {
        $process.Dispose()
    }
}

function Get-RelativeFileList {
    [CmdletBinding()]
    [OutputType([string[]])]
    param(
        [Parameter(Mandatory)] [string] $Directory
    )

    $root = (Resolve-Path -LiteralPath $Directory).Path.TrimEnd('\', '/')
    $items = @(Get-ChildItem -LiteralPath $root -File -Recurse -Force | Sort-Object -Property FullName)
    $relative = [Collections.Generic.List[string]]::new()
    foreach ($item in $items) {
        $relative.Add($item.FullName.Substring($root.Length + 1))
    }
    return $relative.ToArray()
}

function Assert-InstallLayout {
    [CmdletBinding()]
    [OutputType([void])]
    param(
        [Parameter(Mandatory)] [string] $InstallDir,
        [Parameter(Mandatory)] [string] $ModuleDir,
        [Parameter(Mandatory)] [string[]] $ExpectedModuleFiles,
        [Parameter(Mandatory)] [string] $ArpPath,
        [Parameter(Mandatory)] [string] $ShortcutPath,
        [Parameter(Mandatory)] [string] $ExpectedVersion
    )

    $actualModule = if (Test-Path -LiteralPath $ModuleDir -PathType Container) {
        Get-RelativeFileList -Directory $ModuleDir
    } else {
        @()
    }
    $missing = @(foreach ($item in $ExpectedModuleFiles) {
            if ($actualModule -notcontains $item) {
                $item
            }
        })
    Assert-Condition ($missing.Count -eq 0) (
        "all $($ExpectedModuleFiles.Count) module files installed (missing: $($missing -join ', '))")

    $updaterExe = Join-Path $InstallDir 'SyntheticFaceTracking.Updater.exe'
    $uninstaller = Join-Path $InstallDir 'Uninstall.exe'
    $metadataPath = Join-Path $InstallDir 'install.json'
    Assert-Condition (Test-Path -LiteralPath $updaterExe -PathType Leaf) "updater installed in $InstallDir"
    Assert-Condition (Test-Path -LiteralPath $uninstaller -PathType Leaf) "uninstaller written to $InstallDir"
    Assert-Condition (Test-Path -LiteralPath $metadataPath -PathType Leaf) "install.json written to $InstallDir"

    if (Test-Path -LiteralPath $metadataPath -PathType Leaf) {
        $meta = [IO.File]::ReadAllText($metadataPath) | ConvertFrom-Json
        Assert-Condition ($meta.version -ceq $ExpectedVersion) "install.json version is $ExpectedVersion"
        Assert-Condition ($meta.module_dir -ceq $ModuleDir) 'install.json records module_dir'
    }

    Assert-Condition (Test-Path -LiteralPath $ArpPath) 'Add/Remove Programs entry created'
    if (Test-Path -LiteralPath $ArpPath) {
        $arp = Get-ItemProperty -LiteralPath $ArpPath
        Assert-Condition ($arp.DisplayName -ceq 'Synthetic Face Tracking') "DisplayName ($($arp.DisplayName))"
        Assert-Condition ($arp.DisplayVersion -ceq $ExpectedVersion) "DisplayVersion ($($arp.DisplayVersion))"
        Assert-Condition ($arp.Publisher -ceq 'WhyKnot') "Publisher ($($arp.Publisher))"
        Assert-Condition ($arp.InstallLocation -ceq $InstallDir) "InstallLocation ($($arp.InstallLocation))"
        Assert-Condition ($arp.ModuleDir -ceq $ModuleDir) "ModuleDir ($($arp.ModuleDir))"
        Assert-Condition ($arp.EstimatedSize -gt 0) "EstimatedSize ($($arp.EstimatedSize))"
    }

    Assert-Condition (Test-Path -LiteralPath $ShortcutPath -PathType Leaf) 'Start menu updater shortcut created'

    $versionRun = Invoke-ConsoleOutput -FilePath $updaterExe -Arguments @('--version')
    Assert-Condition ($versionRun.ExitCode -eq 0) "updater --version exits 0 (got $($versionRun.ExitCode))"
    Assert-Condition ($versionRun.Output -match [regex]::Escape("Module:  $ExpectedVersion")) (
        'updater --version reads installed module version')
}

$script:failures = [Collections.Generic.List[string]]::new()
$setupPath = (Resolve-Path -LiteralPath $Setup).Path
$expectedFiles = Get-RelativeFileList -Directory $ModuleContents
$arpPath = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\SyntheticFaceTracking'
$shortcutPath = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\Update Synthetic Face Tracking.lnk'
$settingsDir = Join-Path $env:APPDATA 'VRCFaceTracking\SyntheticFaceTracking'

if (Test-Path -LiteralPath $arpPath) {
    throw 'Refusing to run installer smoke test: Synthetic Face Tracking is already registered in HKCU.'
}
if (Test-Path -LiteralPath $shortcutPath) {
    throw "Refusing to run installer smoke test: $shortcutPath already exists."
}
if (@(Get-Process -Name VRCFaceTracking, VRCFaceTracking.ModuleProcess -ErrorAction SilentlyContinue).Count -gt 0) {
    throw 'Refusing to run installer smoke test while VRCFaceTracking is running.'
}

$root = Join-Path ([IO.Path]::GetTempPath()) ('sft setup smoke-' + [guid]::NewGuid().ToString('N'))
$firstDir = Join-Path $root 'first'
$secondDir = Join-Path $root 'second'
$moduleDir = Join-Path $root 'CustomLibs\f5a7c3d2-6b1e-4c8f-9a40-2e7d81b6c935'
$settingsSeed = Join-Path $settingsDir 'smoke-settings.json'
$createdSettingsDir = -not (Test-Path -LiteralPath $settingsDir)

$null = [IO.Directory]::CreateDirectory($settingsDir)
[IO.File]::WriteAllText($settingsSeed, "{`n  `"eye_tracking`": false`n}`n")

try {
    $code = Invoke-ProcessChecked -FilePath $setupPath -Arguments "/S /MODULEDIR=`"$moduleDir`" /D=$firstDir"
    Assert-Condition ($code -eq 0) "fresh silent install exits 0 (got $code)"
    $layout = @{
        InstallDir          = $firstDir
        ModuleDir           = $moduleDir
        ExpectedModuleFiles = $expectedFiles
        ArpPath             = $arpPath
        ShortcutPath        = $shortcutPath
        ExpectedVersion     = $Version
    }
    Assert-InstallLayout @layout

    $code = Invoke-ProcessChecked -FilePath $setupPath -Arguments "/S /MODULEDIR=`"$moduleDir`" /D=$secondDir"
    Assert-Condition ($code -eq 0) "move install to new folder exits 0 (got $code)"
    Assert-Condition (-not (Test-Path -LiteralPath $firstDir)) 'previous install folder removed on move'
    $layout.InstallDir = $secondDir
    Assert-InstallLayout @layout

    $code = Invoke-ProcessChecked -FilePath $setupPath -Arguments "/S /MODULEDIR=`"$moduleDir`" /D=$secondDir"
    Assert-Condition ($code -eq 0) "reinstall over same folder exits 0 (got $code)"
    Assert-InstallLayout @layout

    $uninstaller = Join-Path $secondDir 'Uninstall.exe'
    $code = Invoke-ProcessChecked -FilePath $uninstaller -Arguments "/S _?=$secondDir"
    Assert-Condition ($code -eq 0) "silent uninstall exits 0 (got $code)"
    Assert-Condition (-not (Test-Path -LiteralPath $arpPath)) 'Add/Remove Programs entry removed on uninstall'
    Assert-Condition (-not (Test-Path -LiteralPath $shortcutPath)) 'Start menu shortcut removed on uninstall'
    Assert-Condition (-not (Test-Path -LiteralPath $moduleDir)) 'module directory removed on uninstall'
    Assert-Condition (Test-Path -LiteralPath $settingsSeed -PathType Leaf) 'silent uninstall keeps user settings'
} finally {
    if (Test-Path -LiteralPath $settingsSeed -PathType Leaf) {
        [IO.File]::Delete($settingsSeed)
    }
    if ($createdSettingsDir -and (Test-Path -LiteralPath $settingsDir)) {
        if (@(Get-ChildItem -LiteralPath $settingsDir -Force).Count -eq 0) {
            Remove-Item -LiteralPath $settingsDir -Force
        }
    }
    if (Test-Path -LiteralPath $root) {
        Remove-Item -LiteralPath $root -Recurse -Force
    }
}

if ($script:failures.Count -gt 0) {
    throw "$($script:failures.Count) installer smoke assertion(s) failed."
}

exit 0
