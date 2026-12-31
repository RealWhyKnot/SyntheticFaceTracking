using SyntheticFaceTracking.FaceModule.Eye.Oculomotor;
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
    private const float SilentRmsFloor = 0.0032f;
    private const float FastOnsetRms = 0.0060f;
    private const float SilentDiffFloor = 0.0010f;
    private const float DecayMaxRms = 0.0028f;
    private const float MinNoiseFloorRms = 0.0001f;
    private const float MaxNoiseFloorRms = 0.0055f;
    private const float SpeechSnrRatio = 2.0f;
    private const int SpeechHangoverBlocks = 28;
    private const int SilenceDecayStartBlocks = 40;
    private const int EmotionSilenceDecayStartBlocks = 125;
    private const float GateReleaseDecay = 0.72f;
    private const float HiddenSilenceDecay = 0.95f;
    private const float EmotionHiddenSilenceDecay = 0.985f;

    private readonly Lock _gate = new();
    private readonly FaceNetwork _network;
    private readonly VoiceEmotionTracker? _emotionTracker;
    private readonly ExpressionShaper _shaper;
    private readonly TimeProvider _time;
    private readonly IReadOnlyList<bool> _supported;
    private readonly float[] _block = new float[MelFeatures.BlockSamples];
    private readonly float[] _raw;
    private readonly float[] _target;
    private readonly float[] _current;
    private int _filled;
    private int _warmed;
    private float _noiseFloorRms = 0.0004f;
    private float _activityGate;
    private int _activeStreak;
    private int _silentBlocks = SilenceDecayStartBlocks;
    private int _quietFloorBlocks;
    private long _heardAt;
    private long _movedAt;
    private int _settled = 1;

    public FaceStream(
        FaceModel model,
        TimeProvider time,
        float expressionStrength = 1.0f,
        VoiceEmotionModel? emotionModel = null)
    {
        _network = new FaceNetwork(model);
        _emotionTracker = emotionModel is not null ? new VoiceEmotionTracker(emotionModel) : null;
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

    public VoiceEmotionState CurrentEmotion
    {
        get
        {
            lock (_gate)
            {
                return _emotionTracker is not null ? _emotionTracker.Current : VoiceEmotionState.Calm;
            }
        }
    }

    public void Reset()
    {
        lock (_gate)
        {
            _network.Reset();
            _emotionTracker?.Reset();
            _filled = 0;
            _warmed = 0;
            _noiseFloorRms = 0.0004f;
            _activityGate = 0.0f;
            _activeStreak = 0;
            _silentBlocks = SilenceDecayStartBlocks;
            _quietFloorBlocks = 0;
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
                    _block[_filled + index] = float.IsFinite(sample) ? Math.Clamp(sample, -16.0f, 16.0f) : 0.0f;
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
            if (silent)
            {
                _emotionTracker?.DecayTowardCalm((float)elapsed.TotalSeconds);
            }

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

            if (HasActiveEmotion())
            {
                allZero = false;
            }

            Volatile.Write(ref _settled, allZero ? 1 : 0);
            return _current;
        }
    }

    private void Advance()
    {
        (float blockRms, float diffRms) = ComputeBlockLevels(_block);
        UpdateActivityGate(blockRms, diffRms);
        _network.Step(_block, _raw);
        _emotionTracker?.Step(_block, speechActive: _activityGate > 0.0f && _warmed >= WarmupBlocks);
        if (_activityGate == 0.0f && _quietFloorBlocks > SilenceDecayStartBlocks)
        {
            _network.DecayHiddenState(HiddenSilenceDecay);
            if (_quietFloorBlocks > EmotionSilenceDecayStartBlocks)
            {
                _emotionTracker?.DecayHiddenState(EmotionHiddenSilenceDecay);
            }
        }

        Blocks++;
        if (_warmed < WarmupBlocks)
        {
            _warmed++;
            return;
        }

        float gain = _activityGate;
        if (_warmed < WarmupBlocks + RampBlocks)
        {
            _warmed++;
            gain *= (float)(_warmed - WarmupBlocks) / RampBlocks;
        }

        bool anyActive = false;
        for (int index = 0; index < _raw.Length; index++)
        {
            float clamped = _supported[index] && float.IsFinite(_raw[index]) && gain > 0.0f
                ? _shaper.Shape(index, _raw[index]) * gain
                : 0.0f;
            float next = clamped < Settled ? 0.0f : clamped;
            _target[index] = next;
            if (next != 0.0f)
            {
                anyActive = true;
            }
        }

        if (!anyActive && HasActiveEmotion())
        {
            anyActive = true;
        }

        if (anyActive)
        {
            Volatile.Write(ref _settled, 0);
        }
    }

    private bool HasActiveEmotion() =>
        _emotionTracker is not null
        && (_emotionTracker.Current.ExpressiveStrength > 0.0f || _emotionTracker.Current.Arousal > 0.0f);

    private void UpdateActivityGate(float blockRms, float diffRms)
    {
        if (blockRms <= DecayMaxRms)
        {
            _quietFloorBlocks++;
        }
        else
        {
            _quietFloorBlocks = 0;
        }

        if (diffRms < _noiseFloorRms)
        {
            _noiseFloorRms += (diffRms - _noiseFloorRms) * 0.25f;
        }
        else if (diffRms < (_noiseFloorRms * 2.0f) + 0.0006f)
        {
            float adapt = _warmed < WarmupBlocks ? 0.14f : 0.03f;
            _noiseFloorRms += (diffRms - _noiseFloorRms) * adapt;
        }

        _noiseFloorRms = Math.Clamp(_noiseFloorRms, MinNoiseFloorRms, MaxNoiseFloorRms);
        float diffThreshold = Math.Max(SilentDiffFloor, _noiseFloorRms * SpeechSnrRatio);
        if (blockRms >= SilentRmsFloor && diffRms >= diffThreshold)
        {
            _activeStreak++;
            if (_activityGate > 0.0f || blockRms >= FastOnsetRms || _activeStreak >= 2)
            {
                _silentBlocks = 0;
                _activityGate = 1.0f;
                return;
            }
        }
        else
        {
            _activeStreak = 0;
        }

        _silentBlocks++;
        if (_silentBlocks <= SpeechHangoverBlocks)
        {
            return;
        }

        _activityGate *= GateReleaseDecay;
        if (_activityGate < 0.005f)
        {
            _activityGate = 0.0f;
        }
    }

    private static (float Rms, float DiffRms) ComputeBlockLevels(float[] samples)
    {
        double sumSq = 0.0;
        double diffSq = 0.0;
        float prev = samples[0];
        for (int index = 0; index < samples.Length; index++)
        {
            float sample = samples[index];
            double sampleValue = sample;
            sumSq += sampleValue * sampleValue;
            double delta = sample - prev;
            diffSq += delta * delta;
            prev = sample;
        }

        return (MathF.Sqrt((float)(sumSq / samples.Length)), MathF.Sqrt((float)(diffSq / samples.Length)));
    }
}
