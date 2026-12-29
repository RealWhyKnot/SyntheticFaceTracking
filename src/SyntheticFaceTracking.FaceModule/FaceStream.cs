using SyntheticFaceTracking.Recorder;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class FaceStream : IAudioSink
{
    private static readonly TimeSpan FollowTime = TimeSpan.FromMilliseconds(8);
    private static readonly TimeSpan ReleaseTime = TimeSpan.FromMilliseconds(120);
    private static readonly TimeSpan SilentAfter = TimeSpan.FromMilliseconds(300);
    private static readonly TimeSpan MaxTimestampAge = TimeSpan.FromSeconds(5);

    private const float Settled = 0.0005f;
    private const int WarmupBlocks = 30;
    private const int RampBlocks = 10;

    private readonly Lock _gate = new();
    private readonly FaceNetwork _network;
    private readonly ExpressionShaper _shaper;
    private readonly TimeProvider _time;
    private readonly IReadOnlyList<bool> _supported;
    private readonly float[] _block = new float[MelFeatures.BlockSamples];
    private readonly float[] _raw;
    private readonly float[] _target;
    private readonly float[] _current;
    private int _filled;
    private int _warmed;
    private long _heardAt;
    private long _movedAt;
    private int _settled = 1;

    public FaceStream(FaceModel model, TimeProvider time, float expressionStrength = 1.0f)
    {
        _network = new FaceNetwork(model);
        _shaper = new ExpressionShaper(model.Header.Channels, expressionStrength);
        _time = time;
        _supported = model.Header.Supported;
        _raw = new float[_network.Outputs];
        _target = new float[_network.Outputs];
        _current = new float[_network.Outputs];
        _movedAt = time.GetTimestamp();
        _heardAt = _movedAt;
    }

    public long Blocks { get; private set; }

    public bool IsSettled => Volatile.Read(ref _settled) != 0;

    public void Reset()
    {
        lock (_gate)
        {
            _network.Reset();
            _filled = 0;
            _warmed = 0;
            Array.Clear(_target);
        }
    }

    public void WriteAudio(ReadOnlySpan<float> samples, long lastSampleTimestamp)
    {
        lock (_gate)
        {
            long now = _time.GetTimestamp();
            TimeSpan age = _time.GetElapsedTime(lastSampleTimestamp, now);
            _heardAt = age >= TimeSpan.Zero && age <= MaxTimestampAge ? lastSampleTimestamp : now;
            while (!samples.IsEmpty)
            {
                int take = Math.Min(samples.Length, _block.Length - _filled);
                for (int index = 0; index < take; index++)
                {
                    float sample = samples[index];
                    _block[_filled + index] = float.IsFinite(sample) ? sample : 0.0f;
                }

                samples = samples[take..];
                _filled += take;
                if (_filled == _block.Length)
                {
                    _filled = 0;
                    Advance();
                }
            }
        }
    }

    public ReadOnlySpan<float> Sample()
    {
        lock (_gate)
        {
            long now = _time.GetTimestamp();
            TimeSpan elapsed = _time.GetElapsedTime(_movedAt, now);
            if (elapsed < TimeSpan.Zero)
            {
                elapsed = TimeSpan.Zero;
            }

            _movedAt = now;
            bool silent = _time.GetElapsedTime(_heardAt, now) > SilentAfter;
            float step = (float)(1.0 - Math.Exp(-elapsed / (silent ? ReleaseTime : FollowTime)));
            bool allZero = true;
            for (int index = 0; index < _current.Length; index++)
            {
                float target = silent ? 0.0f : _target[index];
                float remaining = target - _current[index];
                float next = Math.Abs(remaining) < Settled ? target : _current[index] + (remaining * step);
                _current[index] = next;
                if (next != 0.0f || target != 0.0f)
                {
                    allZero = false;
                }
            }

            Volatile.Write(ref _settled, allZero ? 1 : 0);
            return _current;
        }
    }

    private void Advance()
    {
        _network.Step(_block, _raw);
        Blocks++;
        if (_warmed < WarmupBlocks)
        {
            _warmed++;
            return;
        }

        float gain = 1.0f;
        if (_warmed < WarmupBlocks + RampBlocks)
        {
            _warmed++;
            gain = (float)(_warmed - WarmupBlocks) / RampBlocks;
        }

        bool anyActive = false;
        for (int index = 0; index < _raw.Length; index++)
        {
            float clamped = _supported[index] && float.IsFinite(_raw[index])
                ? _shaper.Shape(index, _raw[index]) * gain
                : 0.0f;
            float next = clamped < Settled ? 0.0f : clamped;
            _target[index] = next;
            if (next != 0.0f)
            {
                anyActive = true;
            }
        }

        if (anyActive)
        {
            Volatile.Write(ref _settled, 0);
        }
    }
}
