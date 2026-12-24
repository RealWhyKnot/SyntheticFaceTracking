using System.Buffers.Binary;

namespace SyntheticFaceTracking.Recorder;

internal sealed class PcmWavWriter : IDisposable
{
    public const int HeaderBytes = 44;
    private const int ChunkSamples = 4096;

    private readonly FileStream _stream;
    private readonly byte[] _chunk = new byte[ChunkSamples * AudioFormat.BytesPerSample];
    private bool _disposed;

    public PcmWavWriter(string path)
    {
        _stream = new FileStream(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.Read, 1 << 16);
        Span<byte> header = stackalloc byte[HeaderBytes];
        WriteHeader(header, 0);
        _stream.Write(header);
    }

    public long SamplesWritten { get; private set; }

    public static void WriteHeader(Span<byte> header, long dataBytes)
    {
        uint data = (uint)Math.Min(dataBytes, uint.MaxValue - HeaderBytes);
        const int ByteRate = AudioFormat.SampleRate * AudioFormat.Channels * AudioFormat.BytesPerSample;
        "RIFF"u8.CopyTo(header);
        BinaryPrimitives.WriteUInt32LittleEndian(header[4..], data + HeaderBytes - 8);
        "WAVEfmt "u8.CopyTo(header[8..]);
        BinaryPrimitives.WriteInt32LittleEndian(header[16..], 16);
        BinaryPrimitives.WriteInt16LittleEndian(header[20..], 1);
        BinaryPrimitives.WriteInt16LittleEndian(header[22..], AudioFormat.Channels);
        BinaryPrimitives.WriteInt32LittleEndian(header[24..], AudioFormat.SampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(header[28..], ByteRate);
        BinaryPrimitives.WriteInt16LittleEndian(header[32..], AudioFormat.Channels * AudioFormat.BytesPerSample);
        BinaryPrimitives.WriteInt16LittleEndian(header[34..], AudioFormat.BitsPerSample);
        "data"u8.CopyTo(header[36..]);
        BinaryPrimitives.WriteUInt32LittleEndian(header[40..], data);
    }

    public static short ToPcm16(float sample) =>
        float.IsFinite(sample)
            ? (short)Math.Round(Math.Clamp(sample, -1f, 1f) * short.MaxValue, MidpointRounding.AwayFromZero)
            : (short)0;

    public void Write(ReadOnlySpan<float> samples)
    {
        while (!samples.IsEmpty)
        {
            int count = Math.Min(samples.Length, ChunkSamples);
            for (int sampleIndex = 0; sampleIndex < count; sampleIndex++)
            {
                BinaryPrimitives.WriteInt16LittleEndian(_chunk.AsSpan(sampleIndex * AudioFormat.BytesPerSample), ToPcm16(samples[sampleIndex]));
            }

            _stream.Write(_chunk, 0, count * AudioFormat.BytesPerSample);
            SamplesWritten += count;
            samples = samples[count..];
        }
    }

    public void WriteSilence(long count)
    {
        Array.Clear(_chunk);
        while (count > 0)
        {
            int chunk = (int)Math.Min(count, ChunkSamples);
            _stream.Write(_chunk, 0, chunk * AudioFormat.BytesPerSample);
            SamplesWritten += chunk;
            count -= chunk;
        }
    }

    public void Checkpoint()
    {
        long end = _stream.Position;
        Span<byte> header = stackalloc byte[HeaderBytes];
        WriteHeader(header, SamplesWritten * AudioFormat.BytesPerSample);
        _stream.Position = 0;
        _stream.Write(header);
        _stream.Position = end;
        _stream.Flush(flushToDisk: true);
    }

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
