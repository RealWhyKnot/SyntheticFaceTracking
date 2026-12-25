using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace SyntheticFaceTracking.Updater;

internal static class SetupLauncher
{
    public static string BuildArguments(
        bool silent,
        int waitProcessId,
        string? installDirectory,
        string? moduleDirectory,
        string? relaunchHostPath)
    {
        var builder = new StringBuilder();
        builder.Append(silent ? "/S" : "/UPDATE");

        if (waitProcessId > 0)
        {
            builder.Append(CultureInfo.InvariantCulture, $" /WAITPID={waitProcessId}");
        }

        if (!string.IsNullOrWhiteSpace(moduleDirectory))
        {
            string cleanModuleDir = SanitizePath(moduleDirectory, "module directory");
            builder.Append($" /MODULEDIR=\"{cleanModuleDir}\"");
        }

        if (!silent && !string.IsNullOrWhiteSpace(relaunchHostPath))
        {
            string cleanHost = SanitizePath(relaunchHostPath, "VRCFaceTracking path");
            builder.Append($" /RELAUNCHVRCFT=\"{cleanHost}\"");
        }

        if (!string.IsNullOrWhiteSpace(installDirectory))
        {
            string cleanInstallDir = SanitizePath(installDirectory, "install directory");
            builder.Append($" /D={cleanInstallDir}");
        }

        return builder.ToString();
    }

    public static Process Start(
        string setupExePath,
        bool silent,
        int waitProcessId,
        string? installDirectory,
        string? moduleDirectory,
        string? relaunchHostPath)
    {
        if (!File.Exists(setupExePath))
        {
            throw new FileNotFoundException("Downloaded installer file is missing.", setupExePath);
        }

        string arguments = BuildArguments(silent, waitProcessId, installDirectory, moduleDirectory, relaunchHostPath);
        var startInfo = new ProcessStartInfo(setupExePath)
        {
            Arguments = arguments,
            UseShellExecute = false,
            WorkingDirectory = Path.GetDirectoryName(setupExePath) ?? string.Empty,
        };

        return Process.Start(startInfo)
            ?? throw new InvalidOperationException("Could not start the installer process.");
    }

    private static string SanitizePath(string value, string label)
    {
        string trimmed = value.Trim().TrimEnd('\\', '/');
        return trimmed.Contains('"', StringComparison.Ordinal)
            || trimmed.Contains('\r', StringComparison.Ordinal)
            || trimmed.Contains('\n', StringComparison.Ordinal)
            ? throw new InvalidOperationException($"Invalid characters in {label}.")
            : trimmed;
    }
}
