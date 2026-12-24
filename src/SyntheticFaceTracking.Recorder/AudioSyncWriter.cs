using System.Buffers.Binary;

namespace SyntheticFaceTracking.Recorder;

internal sealed class AudioSyncWriter : IDisposable
{
    public const int Version = 1;
    public const int HeaderBytes = 32;
    public const int RecordBytes = 20;

    private readonly FileStream _stream;
    private readonly byte[] _record = new byte[RecordBytes];
    private bool _disposed;

    public AudioSyncWriter(string path, long stopwatchFrequency, long sessionStartTicks)
    {
        _stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read, 1 << 14);
        Span<byte> header = stackalloc byte[HeaderBytes];
        Magic.CopyTo(header);
        BinaryPrimitives.WriteInt32LittleEndian(header[4..], Version);
        BinaryPrimitives.WriteInt32LittleEndian(header[8..], AudioFormat.SampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(header[12..], HeaderBytes);
        BinaryPrimitives.WriteInt64LittleEndian(header[16..], stopwatchFrequency);
        BinaryPrimitives.WriteInt64LittleEndian(header[24..], sessionStartTicks);
        _stream.Write(header);
    }

    public static ReadOnlySpan<byte> Magic => "SFAS"u8;

    public void Write(long cumulativeSamples, long callbackEndTicks, long gapFilledSamples)
    {
        BinaryPrimitives.WriteInt64LittleEndian(_record, cumulativeSamples);
        BinaryPrimitives.WriteInt64LittleEndian(_record.AsSpan(8), callbackEndTicks);
        BinaryPrimitives.WriteInt32LittleEndian(_record.AsSpan(16), (int)Math.Min(gapFilledSamples, int.MaxValue));
        _stream.Write(_record);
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
