using System.Diagnostics;
using System.IO.Compression;
using System.Text.Json;

namespace SyntheticFaceTracking.Updater;

internal static class ModuleZipInstaller
{
    public const int MaxArchiveEntries = 256;
    public const long MaxTotalUncompressedBytes = 128L * 1024 * 1024;
    public const long MaxSingleFileBytes = 64L * 1024 * 1024;

    public static async Task InstallAsync(
        string zipPath,
        IntegrityManifest manifest,
        string targetModuleDirectory,
        CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(targetModuleDirectory) || !Path.IsPathRooted(targetModuleDirectory))
        {
            throw new InvalidOperationException("Module install path is not valid.");
        }

        string targetFull = Path.GetFullPath(targetModuleDirectory).TrimEnd('\\', '/');
        string parentDir = Path.GetDirectoryName(targetFull)
            ?? throw new InvalidOperationException("Module parent directory could not be resolved.");

        Directory.CreateDirectory(parentDir);

        string token = Guid.NewGuid().ToString("N");
        string stagingDir = Path.Combine(parentDir, $".staging-{token}");
        string backupDir = Path.Combine(parentDir, $".backup-{token}");

        try
        {
            Directory.CreateDirectory(stagingDir);
            await ExtractSafelyAsync(zipPath, stagingDir, cancellationToken);
            ValidateModulePayload(stagingDir);
            await IntegrityManifest.VerifyDirectoryAsync(stagingDir, manifest.Contents, cancellationToken);
            ClearZoneIdentifiers(stagingDir);
            SwapIntoTarget(stagingDir, backupDir, targetFull);
        }
        catch
        {
            TryDeleteDirectory(stagingDir);
            throw;
        }
    }

    private static void SwapIntoTarget(string stagingDir, string backupDir, string targetFull)
    {
        bool movedBackup = false;
        bool movedTarget = false;
        try
        {
            if (Directory.Exists(targetFull))
            {
                Directory.Move(targetFull, backupDir);
                movedBackup = true;
            }

            Directory.Move(stagingDir, targetFull);
            movedTarget = true;
        }
        catch
        {
            if (!movedTarget && movedBackup && Directory.Exists(backupDir) && !Directory.Exists(targetFull))
            {
                TryRestoreBackup(backupDir, targetFull);
            }

            throw;
        }

        if (movedBackup)
        {
            TryDeleteDirectory(backupDir);
        }
    }

    private static async Task ExtractSafelyAsync(string zipPath, string destinationDirectory, CancellationToken cancellationToken)
    {
        string destinationRoot = Path.GetFullPath(destinationDirectory);
        string destinationPrefix = destinationRoot.EndsWith(Path.DirectorySeparatorChar)
            ? destinationRoot
            : destinationRoot + Path.DirectorySeparatorChar;

        long totalBytes = 0;
        int entryCount = 0;

        await using FileStream archiveStream = new(zipPath, FileMode.Open, FileAccess.Read, FileShare.Read, 81920, useAsync: true);
        using var archive = new ZipArchive(archiveStream, ZipArchiveMode.Read, leaveOpen: false);

        foreach (ZipArchiveEntry entry in archive.Entries)
        {
            cancellationToken.ThrowIfCancellationRequested();
            entryCount++;
            if (entryCount > MaxArchiveEntries)
            {
                throw new InvalidDataException($"Archive has more than {MaxArchiveEntries} entries.");
            }

            string normalized = entry.FullName.Replace('\\', '/');
            if (normalized.EndsWith('/'))
            {
                continue;
            }

            IntegrityManifest.ValidateRelativeContentPath(normalized);
            string outputPath = Path.GetFullPath(Path.Combine(destinationRoot, normalized.Replace('/', Path.DirectorySeparatorChar)));
            if (!outputPath.StartsWith(destinationPrefix, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException($"Archive entry '{entry.FullName}' escapes destination folder.");
            }

            totalBytes = await ExtractEntryAsync(entry, outputPath, totalBytes, cancellationToken);
        }
    }

    private static async Task<long> ExtractEntryAsync(
        ZipArchiveEntry entry,
        string outputPath,
        long totalBytes,
        CancellationToken cancellationToken)
    {
        string? outputDir = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrWhiteSpace(outputDir))
        {
            Directory.CreateDirectory(outputDir);
        }

        long fileBytes = 0;
        byte[] buffer = new byte[65536];
        await using Stream entryStream = await entry.OpenAsync(cancellationToken);
        await using FileStream fileStream = new(outputPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, 65536, useAsync: true);

        while (true)
        {
            int read = await entryStream.ReadAsync(buffer, cancellationToken);
            if (read == 0)
            {
                return totalBytes;
            }

            fileBytes += read;
            totalBytes += read;
            if (fileBytes > MaxSingleFileBytes)
            {
                throw new InvalidDataException($"Archive entry '{entry.FullName}' exceeds size limit.");
            }

            if (totalBytes > MaxTotalUncompressedBytes)
            {
                throw new InvalidDataException("Archive exceeds total uncompressed size limit.");
            }

            await fileStream.WriteAsync(buffer.AsMemory(0, read), cancellationToken);
        }
    }

    private static void ValidateModulePayload(string stagingDir)
    {
        string dllPath = Path.Combine(stagingDir, InstallStateReader.ModuleDllName);
        if (!File.Exists(dllPath))
        {
            throw new InvalidDataException($"Archive is missing {InstallStateReader.ModuleDllName}.");
        }

        string manifestPath = Path.Combine(stagingDir, "module.json");
        if (!File.Exists(manifestPath))
        {
            throw new InvalidDataException("Archive is missing module.json.");
        }

        ModuleManifest? manifest;
        using (FileStream stream = File.OpenRead(manifestPath))
        {
            manifest = JsonSerializer.Deserialize(stream, UpdaterJsonContext.Default.ModuleManifest);
        }

        if (manifest is null
            || !string.Equals(manifest.ModuleId, InstallStateReader.ModuleId, StringComparison.OrdinalIgnoreCase)
            || !string.Equals(manifest.DllFileName, InstallStateReader.ModuleDllName, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException("Archive module.json does not match Synthetic Face Tracking.");
        }
    }

    private static void ClearZoneIdentifiers(string directory)
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        foreach (string file in Directory.GetFiles(directory, "*", SearchOption.AllDirectories))
        {
            string zonePath = file + ":Zone.Identifier";
            if (NativeMethods.GetFileAttributes(zonePath) != NativeMethods.InvalidFileAttributes)
            {
                _ = NativeMethods.DeleteFile(zonePath);
            }
        }
    }

    private static void TryRestoreBackup(string backupDir, string targetFull)
    {
        try
        {
            Directory.Move(backupDir, targetFull);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Trace.WriteLine($"Could not restore backup {backupDir}: {ex.Message}");
        }
    }

    private static void TryDeleteDirectory(string path)
    {
        if (!Directory.Exists(path))
        {
            return;
        }

        try
        {
            Directory.Delete(path, recursive: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Trace.WriteLine($"Ignoring temp directory cleanup failure for {path}: {ex.Message}");
        }
    }
}
