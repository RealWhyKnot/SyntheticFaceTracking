using System.ComponentModel;
using System.Diagnostics;
using Microsoft.Win32;

namespace SyntheticFaceTracking.Updater;

internal static class HostProcessControl
{
    private const string HostExeName = "VRCFaceTracking.exe";
    private const string HostProcessName = "VRCFaceTracking";
    private const string ModuleProcessName = "VRCFaceTracking.ModuleProcess";
    private const string VrcftUninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\VRCFaceTracking";
    private const string SteamRegistryKey = @"Software\Valve\Steam";

    public static bool IsHostRunning() =>
        HasProcesses(HostProcessName) || HasProcesses(ModuleProcessName);

    public static string? FindRunningHostExecutable()
    {
        Process[] processes = Process.GetProcessesByName(HostProcessName);
        try
        {
            foreach (Process process in processes)
            {
                try
                {
                    string? fileName = process.MainModule?.FileName;
                    if (!string.IsNullOrWhiteSpace(fileName) && File.Exists(fileName))
                    {
                        return fileName;
                    }
                }
                catch (Exception ex) when (ex is Win32Exception or InvalidOperationException or NotSupportedException)
                {
                    Trace.WriteLine($"Could not inspect VRCFaceTracking process path: {ex.Message}");
                }
            }
        }
        finally
        {
            DisposeAll(processes);
        }

        return null;
    }

    public static string? FindInstalledHostExecutable()
    {
        string? running = FindRunningHostExecutable();
        if (running is not null)
        {
            return running;
        }

        if (OperatingSystem.IsWindows())
        {
            string? fromArp = TryReadRegistryPath(Registry.CurrentUser, VrcftUninstallKey, "InstallLocation", HostExeName);
            if (fromArp is not null)
            {
                return fromArp;
            }
        }

        string localPrograms = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Programs",
            "VRCFaceTracking",
            HostExeName);
        if (File.Exists(localPrograms))
        {
            return localPrograms;
        }

        if (OperatingSystem.IsWindows())
        {
            string? fromSteam = TryReadRegistryPath(
                Registry.CurrentUser,
                SteamRegistryKey,
                "SteamPath",
                Path.Combine("steamapps", "common", "VRCFaceTracking", HostExeName));
            if (fromSteam is not null)
            {
                return fromSteam;
            }
        }

        return null;
    }

    public static async Task<(bool Closed, string? ExecutablePath)> CloseHostGracefullyAsync(
        TimeSpan timeout,
        CancellationToken cancellationToken)
    {
        string? exePath = FindRunningHostExecutable();
        Process[] processes = Process.GetProcessesByName(HostProcessName);
        try
        {
            foreach (Process process in processes)
            {
                try
                {
                    _ = process.CloseMainWindow();
                }
                catch (Exception ex) when (ex is InvalidOperationException or Win32Exception)
                {
                    Trace.WriteLine($"Could not request VRCFaceTracking close: {ex.Message}");
                }
            }
        }
        finally
        {
            DisposeAll(processes);
        }

        long deadline = Environment.TickCount64 + (long)Math.Max(0, timeout.TotalMilliseconds);
        while (IsHostRunning())
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (Environment.TickCount64 >= deadline)
            {
                return (false, exePath);
            }

            await Task.Delay(200, cancellationToken);
        }

        return (true, exePath);
    }

    public static bool TryLaunchHost(string? executablePath)
    {
        if (string.IsNullOrWhiteSpace(executablePath)
            || !File.Exists(executablePath)
            || !string.Equals(Path.GetFileName(executablePath), HostExeName, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        try
        {
            var startInfo = new ProcessStartInfo(executablePath)
            {
                UseShellExecute = true,
                WorkingDirectory = Path.GetDirectoryName(executablePath) ?? string.Empty,
            };
            using var started = Process.Start(startInfo);
            return started is not null;
        }
        catch (Exception ex) when (ex is Win32Exception or InvalidOperationException)
        {
            Trace.WriteLine($"Could not start VRCFaceTracking: {ex.Message}");
            return false;
        }
    }

    private static bool HasProcesses(string name)
    {
        Process[] processes = Process.GetProcessesByName(name);
        try
        {
            return processes.Length > 0;
        }
        finally
        {
            DisposeAll(processes);
        }
    }

    private static string? TryReadRegistryPath(RegistryKey root, string subKey, string valueName, string relativeExe)
    {
        if (!OperatingSystem.IsWindows())
        {
            return null;
        }

        try
        {
            using RegistryKey? key = root.OpenSubKey(subKey);
            if (key?.GetValue(valueName) is not string folder || string.IsNullOrWhiteSpace(folder))
            {
                return null;
            }

            string candidate = Path.Combine(folder.Replace('/', '\\'), relativeExe);
            return File.Exists(candidate) ? candidate : null;
        }
        catch (Exception ex) when (ex is System.Security.SecurityException or UnauthorizedAccessException or IOException)
        {
            Trace.WriteLine($"Could not read registry key {subKey}: {ex.Message}");
            return null;
        }
    }

    private static void DisposeAll(Process[] processes)
    {
        foreach (Process process in processes)
        {
            process.Dispose();
        }
    }
}
