using System.Globalization;
using System.Text.Json;

namespace SyntheticFaceTracking.Recorder;

internal sealed class SessionWriter : IAudioSink, IDisposable
{
    public const string AudioFileName = "audio.wav";
    public const string FramesFileName = "frames.bin";
    public const string SummaryFileName = "session.json";
    public const string AudioSyncFileName = "audio_sync.bin";

    private readonly Lock _audioGate = new();
    private readonly PcmWavWriter _wav;
    private readonly FrameFileWriter _frames;
    private readonly AudioSyncWriter _sync;
    private readonly AudioTimeline _timeline;
    private readonly AudioLevelStats _stats = new();
    private readonly DateTimeOffset _startUtc;
    private readonly long _startTicks;
    private readonly long _frequency;

    private long _validFaceFrames;
    private long _validEyeFrames;
    private long _audioEndTicks;
    private bool _audioStartWritten;
    private bool _closed;
    private bool _framesClosed;

    private SessionWriter(string directory, DateTimeOffset startUtc, long startTicks, long frequency)
    {
        Directory = directory;
        _startUtc = startUtc;
        _startTicks = startTicks;
        _frequency = frequency;
        PcmWavWriter? wav = null;
        FrameFileWriter? frames = null;
        AudioSyncWriter? sync = null;
        try
        {
            wav = new PcmWavWriter(Path.Combine(directory, AudioFileName));
            frames = new FrameFileWriter(Path.Combine(directory, FramesFileName), VdFaceState.Size, frequency, startTicks);
            sync = new AudioSyncWriter(Path.Combine(directory, AudioSyncFileName), frequency, startTicks);
        }
        catch
        {
            sync?.Dispose();
            frames?.Dispose();
            wav?.Dispose();
            throw;
        }

        _wav = wav;
        _frames = frames;
        _sync = sync;
        _timeline = new AudioTimeline(frequency);
        LastChangeTicks = startTicks;
    }

    public string Directory { get; }

    public string MicDevice { get; set; } = "none";

    public string? AudioError { get; set; }

    public string? AudioDisconnectReason { get; set; }

    public long LastChangeTicks { get; set; }

    public long FrameCount => _frames.FrameCount;

    public double RecentDbfs
    {
        get
        {
            lock (_audioGate)
            {
                return _stats.RecentDbfs;
            }
        }
    }

    public static SessionWriter Create(string sessionsRoot, DateTimeOffset startLocal, long startTicks, long frequency)
    {
        System.IO.Directory.CreateDirectory(sessionsRoot);
        string baseName = startLocal.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        string directory = Path.Combine(sessionsRoot, baseName);
        for (int suffix = 2; System.IO.Directory.Exists(directory); suffix++)
        {
            directory = Path.Combine(sessionsRoot, string.Create(CultureInfo.InvariantCulture, $"{baseName}_{suffix}"));
        }

        System.IO.Directory.CreateDirectory(directory);
        return new SessionWriter(directory, startLocal.ToUniversalTime(), startTicks, frequency);
    }

    public void WriteFrame(long timestamp, ReadOnlySpan<byte> faceState)
    {
        var state = VdFaceState.FromBytes(faceState);
        _frames.Write(timestamp - _startTicks, faceState[..VdFaceState.Size]);
        if (state.IsFaceValid)
        {
            _validFaceFrames++;
        }

        if (state.IsEyeValid)
        {
            _validEyeFrames++;
        }
    }

    public void WriteAudio(ReadOnlySpan<float> samples, long lastSampleTimestamp)
    {
        lock (_audioGate)
        {
            if (_closed || samples.IsEmpty)
            {
                return;
            }

            long gap = _timeline.Advance(samples.Length, lastSampleTimestamp);
            if (gap > 0)
            {
                _wav.WriteSilence(gap);
            }

            _audioEndTicks = lastSampleTimestamp;
            _wav.Write(samples);
            _stats.Add(samples);
            _sync.Write(_timeline.Samples, lastSampleTimestamp, gap);
        }
    }

    public SessionSummary Checkpoint(DateTimeOffset nowLocal, long nowTicks)
    {
        lock (_audioGate)
        {
            _wav.Checkpoint();
            _sync.Checkpoint();
        }

        WriteAudioStartOnce();
        _frames.Checkpoint();
        SessionSummary summary = Summarize("recording", nowLocal, nowTicks, discardReason: null);
        WriteSummary(summary);
        return summary;
    }

    public SessionSummary Snapshot(DateTimeOffset nowLocal, long nowTicks) =>
        Summarize("recording", nowLocal, nowTicks, discardReason: null);

    public SessionSummary Close(DateTimeOffset nowLocal, long nowTicks, double minSeconds)
    {
        CloseAudio();
        WriteAudioStartOnce();
        CloseFrames();
        double duration = Seconds(nowTicks - _startTicks);
        string? discard = duration < minSeconds
            ? string.Create(CultureInfo.InvariantCulture, $"shorter than {minSeconds:0.#} s")
            : _validFaceFrames == 0 ? "no valid face frames" : null;
        SessionSummary summary = Summarize(discard is null ? "complete" : "discarded", nowLocal, nowTicks, discard);
        if (discard is null)
        {
            WriteSummary(summary);
        }
        else
        {
            System.IO.Directory.Delete(Directory, recursive: true);
        }

        return summary;
    }

    public void Dispose()
    {
        try
        {
            CloseAudio();
        }
        finally
        {
            CloseFrames();
        }
    }

    private void CloseFrames()
    {
        if (!_framesClosed)
        {
            _framesClosed = true;
            _frames.Dispose();
        }
    }

    private void CloseAudio()
    {
        lock (_audioGate)
        {
            if (_closed)
            {
                return;
            }

            _closed = true;
            try
            {
                _wav.Dispose();
            }
            finally
            {
                _sync.Dispose();
            }
        }
    }

    private void WriteAudioStartOnce()
    {
        long start;
        lock (_audioGate)
        {
            start = _timeline.StartTicks;
        }

        if (start != 0 && !_audioStartWritten)
        {
            _frames.SetAudioStart(start);
            _audioStartWritten = true;
        }
    }

    private SessionSummary Summarize(string status, DateTimeOffset nowLocal, long nowTicks, string? discardReason)
    {
        lock (_audioGate)
        {
            return new SessionSummary
            {
                Status = status,
                Directory = Directory,
                StartUtc = _startUtc,
                EndUtc = nowLocal.ToUniversalTime(),
                DurationS = Math.Round(Seconds(nowTicks - _startTicks), 3),
                FrameCount = _frames.FrameCount,
                ValidFaceFrames = _validFaceFrames,
                ValidEyeFrames = _validEyeFrames,
                AudioSamples = _wav.SamplesWritten,
                SpeechActiveRatio = Math.Round(_stats.SpeechActiveRatio, 4),
                RmsDbfsMean = Math.Round(_stats.MeanDbfs, 2),
                MicDevice = MicDevice,
                AudioError = AudioError,
                AudioDisconnectReason = AudioDisconnectReason,
                AudioGapCount = _timeline.GapCount,
                AudioGapMsTotal = Math.Round(_timeline.GapSamples * 1000.0 / AudioFormat.SampleRate, 1),
                FaceStateBytes = VdFaceState.Size,
                StopwatchFrequency = _frequency,
                SessionStartTicks = _startTicks,
                AudioStartTicks = _timeline.StartTicks,
                AudioEndTicks = _audioEndTicks,
                LastChangeTicks = LastChangeTicks,
                DiscardReason = discardReason,
            };
        }
    }

    private double Seconds(long ticks) => ticks / (double)_frequency;

    private void WriteSummary(SessionSummary summary)
    {
        string target = Path.Combine(Directory, SummaryFileName);
        string temp = target + ".tmp";
        try
        {
            File.WriteAllText(temp, JsonSerializer.Serialize(summary, SessionJsonContext.Default.SessionSummary));
            File.Move(temp, target, overwrite: true);
        }
        finally
        {
            if (File.Exists(temp))
            {
                File.Delete(temp);
            }
        }
    }
}
