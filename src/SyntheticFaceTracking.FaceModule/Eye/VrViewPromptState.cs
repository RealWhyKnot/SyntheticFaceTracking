using System.Text.Json;

namespace SyntheticFaceTracking.FaceModule.Eye;

internal sealed record VrViewPromptState(bool VrViewPromptDismissed = false)
{
    private const string FileName = "prompt_state.json";
    private const long MaxStateBytes = 16 * 1024;

    public static VrViewPromptState Load(string folder)
    {
        if (string.IsNullOrWhiteSpace(folder) || !Path.IsPathRooted(folder))
        {
            return new VrViewPromptState();
        }

        string path = Path.Combine(folder, FileName);
        if (!File.Exists(path))
        {
            return new VrViewPromptState();
        }

        try
        {
            using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            return file.Length > MaxStateBytes
                ? new VrViewPromptState()
                : JsonSerializer.Deserialize(file, ModelJsonContext.Default.VrViewPromptState) ?? new VrViewPromptState();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or NotSupportedException)
        {
            return new VrViewPromptState();
        }
    }

    public static bool SaveDismissed(string folder)
    {
        if (string.IsNullOrWhiteSpace(folder) || !Path.IsPathRooted(folder))
        {
            return false;
        }

        string targetPath = Path.Combine(folder, FileName);
        string tempPath = Path.Combine(folder, $"{FileName}.{Guid.NewGuid():N}.tmp");
        try
        {
            Directory.CreateDirectory(folder);
            byte[] payload = JsonSerializer.SerializeToUtf8Bytes(
                new VrViewPromptState(VrViewPromptDismissed: true),
                ModelJsonContext.Default.VrViewPromptState);
            using (var file = new FileStream(tempPath, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                file.Write(payload);
                file.Flush(flushToDisk: true);
            }

            File.Move(tempPath, targetPath, overwrite: true);
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or NotSupportedException)
        {
            TryDeleteTempFile(tempPath);
            return false;
        }
    }

    private static void TryDeleteTempFile(string tempPath)
    {
        try
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return;
        }
    }
}
