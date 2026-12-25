using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace SyntheticFaceTracking.Recorder;

internal sealed class MonoResampler
{
    private static readonly byte[] SilenceChunk = new byte[4096];

    private readonly BufferedWaveProvider _buffer;
    private readonly ISampleProvider _output;
    private readonly int _inputBlockAlign;
    private readonly double _inputRate;
    private readonly double _outputRate;
    private float[] _scratch;
    private long _inputFrames;
    private long _outputSamples;

    public MonoResampler(WaveFormat inputFormat, int outputRate)
    {
        _buffer = new BufferedWaveProvider(inputFormat, TimeSpan.FromSeconds(2))
        {
            ReadFully = false,
            DiscardOnBufferOverflow = true,
        };
        ISampleProvider mono = ToMono(_buffer.ToSampleProvider());
        _output = mono.WaveFormat.SampleRate == outputRate
            ? mono
            : new WdlResamplingSampleProvider(mono, outputRate);
        _scratch = new float[outputRate / 5];
        _inputBlockAlign = inputFormat.BlockAlign;
        _inputRate = inputFormat.SampleRate;
        _outputRate = outputRate;
    }

    public double PendingSeconds => (_inputFrames / _inputRate) - (_outputSamples / _outputRate);

    public ReadOnlySpan<float> Process(byte[] data, int count) =>
        Process(data.AsSpan(0, count));

    public ReadOnlySpan<float> Process(ReadOnlySpan<byte> data)
    {
        if (data.IsEmpty)
        {
            return [];
        }

        _buffer.AddSamples(data);
        return Drain(data.Length);
    }

    public ReadOnlySpan<float> ProcessSilence(int byteCount)
    {
        if (byteCount <= 0)
        {
            return [];
        }

        int remaining = byteCount;
        while (remaining > 0)
        {
            int chunk = Math.Min(remaining, SilenceChunk.Length);
            _buffer.AddSamples(SilenceChunk.AsSpan(0, chunk));
            remaining -= chunk;
        }

        return Drain(byteCount);
    }

    private ReadOnlySpan<float> Drain(int byteCount)
    {
        _inputFrames += byteCount / _inputBlockAlign;
        int produced = 0;
        while (true)
        {
            if (produced == _scratch.Length)
            {
                Array.Resize(ref _scratch, _scratch.Length * 2);
            }

            int read = _output.Read(_scratch.AsSpan(produced));
            if (read <= 0)
            {
                break;
            }

            produced += read;
        }

        _outputSamples += produced;
        return _scratch.AsSpan(0, produced);
    }

    private static ISampleProvider ToMono(ISampleProvider source) => source.WaveFormat.Channels switch
    {
        1 => source,
        2 => new StereoToMonoSampleProvider(source) { LeftVolume = 0.5f, RightVolume = 0.5f },
        _ => new MultiplexingSampleProvider([source], 1),
    };
}
