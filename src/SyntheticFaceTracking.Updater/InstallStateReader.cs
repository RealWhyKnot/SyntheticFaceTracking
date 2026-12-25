using System.Diagnostics;
using System.Reflection;
using System.Text.Json;

namespace SyntheticFaceTracking.Updater;

internal static class InstallStateReader
{
    public const string ModuleId = "f5a7c3d2-6b1e-4c8f-9a40-2e7d81b6c935";
    public const string ModuleDllName = "SyntheticFaceTracking.dll";
    public const string UninstallerName = "Uninstall.exe";
    public const string MetadataFileName = "install.json";
    private const long MaxJsonBytes = 64 * 1024;

    public static string DefaultModuleDirectory()
    {
        string appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        return string.IsNullOrWhiteSpace(appData)
            ? string.Empty
            : Path.Combine(appData, "VRCFaceTracking", "CustomLibs", ModuleId);
    }

    public static string DefaultInstallDirectory() =>
        AppContext.BaseDirectory.TrimEnd('\\', '/');

    public static string DefaultStagingDirectory()
    {
        string localAppData = Environment.GetFolderPath(
            Environment.SpecialFolder.LocalApplicationData,
            Environment.SpecialFolderOption.DoNotVerify);
        return string.IsNullOrWhiteSpace(localAppData)
            ? Path.Combine(Path.GetTempPath(), "SyntheticFaceTracking", "update")
            : Path.Combine(localAppData, "SyntheticFaceTracking", "update");
    }

    public static ReleaseVersion? CurrentUpdaterVersion()
    {
        Assembly assembly = typeof(InstallStateReader).Assembly;
        string? info = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
        if (!string.IsNullOrWhiteSpace(info))
        {
            int plus = info.IndexOf('+', StringComparison.Ordinal);
            string trimmed = plus >= 0 ? info[..plus] : info;
            if (ReleaseVersion.TryParse(trimmed, out ReleaseVersion parsedInfo))
            {
                return parsedInfo;
            }
        }

        Version? assemblyVersion = assembly.GetName().Version;
        return assemblyVersion is not null
            ? new ReleaseVersion(
                assemblyVersion.Major,
                assemblyVersion.Minor,
                Math.Max(0, assemblyVersion.Build),
                Math.Max(0, assemblyVersion.Revision),
                IsBeta: false)
            : null;
    }

    public static InstallState Read(
        string? moduleDirectoryOverride = null,
        string? installDirectoryOverride = null,
        string? stagingDirectoryOverride = null)
    {
        string installDir = string.IsNullOrWhiteSpace(installDirectoryOverride)
            ? DefaultInstallDirectory()
            : Path.GetFullPath(installDirectoryOverride).TrimEnd('\\', '/');
        InstallMetadata? metadata = TryReadJson(
            Path.Combine(installDir, MetadataFileName),
            UpdaterJsonContext.Default.InstallMetadata);

        string moduleDir = ResolveModuleDirectory(moduleDirectoryOverride, metadata);
        string stagingDir = string.IsNullOrWhiteSpace(stagingDirectoryOverride)
            ? DefaultStagingDirectory()
            : Path.GetFullPath(stagingDirectoryOverride).TrimEnd('\\', '/');

        bool modulePresent = TryReadModuleVersion(moduleDir, out ReleaseVersion? moduleVersion);
        ReleaseVersion? installedVersion = ResolveInstalledVersion(moduleVersion, metadata);
        ReleaseVersion? updaterVersion = CurrentUpdaterVersion();
        ReleaseChannel channel = ResolveChannel(metadata, installedVersion, updaterVersion);
        bool isSetupInstall = !string.IsNullOrWhiteSpace(installDir)
            && File.Exists(Path.Combine(installDir, UninstallerName));

        return new InstallState(
            moduleDir,
            installDir,
            stagingDir,
            installedVersion,
            channel,
            modulePresent,
            isSetupInstall,
            updaterVersion);
    }

    public static void WriteMetadataAtomic(string installDirectory, InstallMetadata metadata)
    {
        if (string.IsNullOrWhiteSpace(installDirectory))
        {
            return;
        }

        Directory.CreateDirectory(installDirectory);
        string path = Path.Combine(installDirectory, MetadataFileName);
        string temp = Path.Combine(installDirectory, $"{MetadataFileName}.{Guid.NewGuid():N}.tmp");
        try
        {
            string json = JsonSerializer.Serialize(metadata, UpdaterJsonContext.Default.InstallMetadata);
            File.WriteAllText(temp, json + "\n");
            File.Move(temp, path, overwrite: true);
        }
        finally
        {
            DeleteTempFileIfPresent(temp);
        }
    }

    public static void DeleteTempFileIfPresent(string path)
    {
        if (!File.Exists(path))
        {
            return;
        }

        try
        {
            File.Delete(path);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Trace.WriteLine($"Ignoring temp file cleanup failure for {path}: {ex.Message}");
        }
    }

    private static string ResolveModuleDirectory(string? moduleDirectoryOverride, InstallMetadata? metadata)
    {
        return !string.IsNullOrWhiteSpace(moduleDirectoryOverride)
            ? Path.GetFullPath(moduleDirectoryOverride).TrimEnd('\\', '/')
            : !string.IsNullOrWhiteSpace(metadata?.ModuleDir) && Path.IsPathRooted(metadata.ModuleDir)
            ? Path.GetFullPath(metadata.ModuleDir).TrimEnd('\\', '/')
            : DefaultModuleDirectory();
    }

    private static bool TryReadModuleVersion(string moduleDir, out ReleaseVersion? moduleVersion)
    {
        moduleVersion = null;
        if (string.IsNullOrWhiteSpace(moduleDir) || !File.Exists(Path.Combine(moduleDir, ModuleDllName)))
        {
            return false;
        }

        ModuleManifest? manifest = TryReadJson(
            Path.Combine(moduleDir, "module.json"),
            UpdaterJsonContext.Default.ModuleManifest);
        if (manifest is null
            || !string.Equals(manifest.ModuleId, ModuleId, StringComparison.OrdinalIgnoreCase)
            || !string.Equals(manifest.DllFileName, ModuleDllName, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        if (ReleaseVersion.TryParse(manifest.Version, out ReleaseVersion parsed))
        {
            moduleVersion = parsed;
        }

        return true;
    }

    private static ReleaseVersion? ResolveInstalledVersion(ReleaseVersion? moduleVersion, InstallMetadata? metadata)
    {
        return moduleVersion is not ReleaseVersion modVer
            ? null
            : ReleaseVersion.TryParse(metadata?.Version, out ReleaseVersion metaVer) && metaVer.MatchesNumeric(modVer)
            ? metaVer
            : modVer;
    }

    private static ReleaseChannel ResolveChannel(
        InstallMetadata? metadata,
        ReleaseVersion? installedVersion,
        ReleaseVersion? updaterVersion)
    {
        return ReleaseChannelParser.TryParse(metadata?.Channel, out ReleaseChannel parsedChannel)
            ? parsedChannel
            : installedVersion is ReleaseVersion effective && effective.IsBeta
            ? ReleaseChannel.Beta
            : updaterVersion is ReleaseVersion selfVersion && selfVersion.IsBeta
            ? ReleaseChannel.Beta
            : ReleaseChannel.Stable;
    }

    private static TValue? TryReadJson<TValue>(string path, System.Text.Json.Serialization.Metadata.JsonTypeInfo<TValue> typeInfo)
        where TValue : class
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            return null;
        }

        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            return stream.Length > MaxJsonBytes
                ? null
                : JsonSerializer.Deserialize(stream, typeInfo);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or NotSupportedException)
        {
            Trace.WriteLine($"Ignoring unreadable metadata at {path}: {ex.Message}");
            return null;
        }
    }
}
