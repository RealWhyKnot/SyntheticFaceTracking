using System.Text;

namespace SyntheticFaceTracking.Recorder;

internal static class LogFile
{
    private const long RotateBytes = 5 * 1024 * 1024;

    public static StreamWriter Open(string path)
    {
        string full = Path.GetFullPath(path);
        string? directory = Path.GetDirectoryName(full);
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }

        var info = new FileInfo(full);
        if (info.Exists && info.Length > RotateBytes)
        {
            try
            {
                File.Move(full, Path.ChangeExtension(full, ".previous.log"), overwrite: true);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                info.Refresh();
            }
        }

        var stream = new FileStream(full, FileMode.Append, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete);
        return new StreamWriter(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false)) { AutoFlush = true };
    }
}
