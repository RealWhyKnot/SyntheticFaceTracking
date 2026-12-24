using System.Globalization;

namespace SyntheticFaceTracking.Recorder;

internal sealed class RecorderLog : IAudioLog
{
    private readonly TextWriter _writer;
    private readonly TimeProvider _time;
    private readonly Lock _gate = new();

    public RecorderLog(TextWriter writer, TimeProvider time)
    {
        _writer = writer;
        _time = time;
    }

    public void Info(string message) => Write("info", message);

    public void Warn(string message) => Write("warn", message);

    public void Error(string message) => Write("error", message);

    private void Write(string level, string message)
    {
        string stamp = _time.GetLocalNow().ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture);
        lock (_gate)
        {
            _writer.WriteLine($"{stamp} {level,-5} {message}");
            _writer.Flush();
        }
    }
}
