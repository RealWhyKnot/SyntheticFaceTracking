using System.Globalization;
using System.Security.Cryptography;

namespace SyntheticFaceTracking.Updater;

internal sealed class IntegrityManifest
{
    public const int MaxManifestBytes = 256 * 1024;

    private IntegrityManifest(IntegrityEntry archive, IReadOnlyList<IntegrityEntry> contents)
    {
        Archive = archive;
        Contents = contents;
    }

    public IntegrityEntry Archive { get; }

    public IReadOnlyList<IntegrityEntry> Contents { get; }

    public static IntegrityManifest Parse(string content, string expectedArchiveName)
    {
        if (string.IsNullOrWhiteSpace(content))
        {
            throw new InvalidDataException("Integrity manifest is empty.");
        }

        if (string.IsNullOrWhiteSpace(expectedArchiveName))
        {
            throw new InvalidDataException("Expected archive name is empty.");
        }

        string[] lines = content.Split('\n');
        var entries = new List<IntegrityEntry>();
        var seenPaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (string rawLine in lines)
        {
            string line = rawLine.TrimEnd('\r');
            if (line.Length == 0)
            {
                continue;
            }

            IntegrityEntry entry = ParseRow(line);
            if (entries.Count == 0)
            {
                if (!string.Equals(entry.RelativePath, expectedArchiveName, StringComparison.Ordinal))
                {
                    throw new InvalidDataException(
                        $"Integrity manifest first entry is '{entry.RelativePath}', expected '{expectedArchiveName}'.");
                }
            }
            else
            {
                ValidateRelativeContentPath(entry.RelativePath);
                if (!seenPaths.Add(entry.RelativePath))
                {
                    throw new InvalidDataException($"Integrity manifest lists '{entry.RelativePath}' more than once.");
                }
            }

            entries.Add(entry);
        }

        return entries.Count == 0
            ? throw new InvalidDataException("Integrity manifest has no entries.")
            : new IntegrityManifest(entries[0], entries.Count > 1 ? entries.GetRange(1, entries.Count - 1) : []);
    }

    public static async Task VerifyFileAsync(string path, IntegrityEntry expected, CancellationToken cancellationToken)
    {
        var info = new FileInfo(path);
        if (!info.Exists)
        {
            throw new InvalidDataException($"Expected file '{expected.RelativePath}' is missing.");
        }

        if (info.Length != expected.Size)
        {
            throw new InvalidDataException(
                $"File '{expected.RelativePath}' is {info.Length} bytes, expected {expected.Size}.");
        }

        string actualHash;
        await using (FileStream stream = new(path, FileMode.Open, FileAccess.Read, FileShare.Read, 81920, useAsync: true))
        {
            byte[] digest = await SHA256.HashDataAsync(stream, cancellationToken);
            actualHash = Convert.ToHexStringLower(digest);
        }

        if (!string.Equals(actualHash, expected.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"SHA-256 mismatch for '{expected.RelativePath}': got {actualHash}, expected {expected.Sha256}.");
        }
    }

    public static async Task VerifyDirectoryAsync(
        string directory,
        IReadOnlyList<IntegrityEntry> expectedContents,
        CancellationToken cancellationToken)
    {
        if (expectedContents.Count == 0)
        {
            return;
        }

        string root = Path.GetFullPath(directory);
        string[] actualFiles = Directory.GetFiles(root, "*", SearchOption.AllDirectories);
        var actualMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (string fullPath in actualFiles)
        {
            string relative = Path.GetRelativePath(root, fullPath).Replace('\\', '/');
            actualMap[relative] = fullPath;
        }

        if (actualMap.Count != expectedContents.Count)
        {
            throw new InvalidDataException(
                $"Extracted archive contains {actualMap.Count} files, expected {expectedContents.Count}.");
        }

        foreach (IntegrityEntry expected in expectedContents)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!actualMap.TryGetValue(expected.RelativePath, out string? fullPath))
            {
                throw new InvalidDataException($"Extracted archive is missing '{expected.RelativePath}'.");
            }

            await VerifyFileAsync(fullPath, expected, cancellationToken);
        }
    }

    public static void ValidateRelativeContentPath(string relativePath)
    {
        if (string.IsNullOrWhiteSpace(relativePath)
            || relativePath.StartsWith('/')
            || relativePath.StartsWith('\\')
            || relativePath.Contains(':', StringComparison.Ordinal)
            || relativePath.Contains('\\', StringComparison.Ordinal))
        {
            throw new InvalidDataException($"Invalid relative path in manifest: '{relativePath}'.");
        }

        string[] segments = relativePath.Split('/');
        foreach (string segment in segments)
        {
            if (segment.Length == 0
                || string.Equals(segment, ".", StringComparison.Ordinal)
                || string.Equals(segment, "..", StringComparison.Ordinal))
            {
                throw new InvalidDataException($"Unsafe relative path in manifest: '{relativePath}'.");
            }

            foreach (char character in segment)
            {
                if (character < ' ')
                {
                    throw new InvalidDataException($"Control character in manifest path: '{relativePath}'.");
                }
            }
        }
    }

    private static IntegrityEntry ParseRow(string line)
    {
        string[] fields = line.Split('\t');
        if (fields.Length != 3)
        {
            throw new InvalidDataException($"Integrity row has {fields.Length} fields, expected 3.");
        }

        string hash = fields[0].Trim();
        if (hash.Length != 64 || !IsHexString(hash))
        {
            throw new InvalidDataException("Integrity row hash is not 64 hex characters.");
        }

        if (!long.TryParse(fields[1], NumberStyles.None, CultureInfo.InvariantCulture, out long size) || size <= 0)
        {
            throw new InvalidDataException($"Integrity row size '{fields[1]}' is not a positive integer.");
        }

        string path = fields[2];
        return string.IsNullOrWhiteSpace(path)
            ? throw new InvalidDataException("Integrity row path is empty.")
            : new IntegrityEntry(hash.ToLowerInvariant(), size, path);
    }

    private static bool IsHexString(string text)
    {
        foreach (char character in text)
        {
            if (!Uri.IsHexDigit(character))
            {
                return false;
            }
        }

        return true;
    }
}
