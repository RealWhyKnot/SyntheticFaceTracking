using System.Buffers.Binary;

namespace SyntheticFaceTracking.Recorder;

internal sealed class FrameFileWriter : IDisposable
{
    public const int Version = 1;
    public const int HeaderBytes = 40;
    public const int AudioStartOffset = 32;

    private readonly FileStream _stream;
    private readonly byte[] _record;
    private bool _disposed;

    public FrameFileWriter(string path, int faceStateBytes, long stopwatchFrequency, long sessionStartTicks)
    {
        _stream = new FileStream(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.Read, 1 << 16);
        _record = new byte[sizeof(long) + faceStateBytes];
        Span<byte> header = stackalloc byte[HeaderBytes];
        WriteHeader(header, faceStateBytes, stopwatchFrequency, sessionStartTicks, 0);
        _stream.Write(header);
    }

    public static ReadOnlySpan<byte> Magic => "SFT1"u8;

    public long FrameCount { get; private set; }

    public int RecordBytes => _record.Length;

    public static void WriteHeader(
        Span<byte> header,
        int faceStateBytes,
        long stopwatchFrequency,
        long sessionStartTicks,
        long audioStartTicks)
    {
        Magic.CopyTo(header);
        BinaryPrimitives.WriteInt32LittleEndian(header[4..], Version);
        BinaryPrimitives.WriteInt32LittleEndian(header[8..], faceStateBytes);
        BinaryPrimitives.WriteInt32LittleEndian(header[12..], HeaderBytes);
        BinaryPrimitives.WriteInt64LittleEndian(header[16..], stopwatchFrequency);
        BinaryPrimitives.WriteInt64LittleEndian(header[24..], sessionStartTicks);
        BinaryPrimitives.WriteInt64LittleEndian(header[AudioStartOffset..], audioStartTicks);
    }

    public void Write(long ticksSinceSessionStart, ReadOnlySpan<byte> faceState)
    {
        if (faceState.Length != _record.Length - sizeof(long))
        {
            throw new ArgumentException($"expected {_record.Length - sizeof(long)} bytes", nameof(faceState));
        }

        BinaryPrimitives.WriteInt64LittleEndian(_record, ticksSinceSessionStart);
        faceState.CopyTo(_record.AsSpan(sizeof(long)));
        _stream.Write(_record);
        FrameCount++;
    }

    public void SetAudioStart(long audioStartTicks)
    {
        long end = _stream.Position;
        Span<byte> value = stackalloc byte[sizeof(long)];
        BinaryPrimitives.WriteInt64LittleEndian(value, audioStartTicks);
        _stream.Position = AudioStartOffset;
        _stream.Write(value);
        _stream.Position = end;
    }

    public void Checkpoint() => _stream.Flush(flushToDisk: true);

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        try
        {
            Checkpoint();
        }
        finally
        {
            _stream.Dispose();
        }
    }
}
