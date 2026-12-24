using System.Globalization;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Recorder;

internal sealed class RecorderCoordinator : IDisposable
{
    private const double SilentMicDbfs = -70.0;
    private static readonly TimeSpan MicRetryMin = TimeSpan.FromSeconds(2);
    private static readonly TimeSpan MicRetryMax = TimeSpan.FromSeconds(30);

    private readonly IFaceStateSource _face;
    private readonly IAudioSource _audio;
    private readonly RecorderOptions _options;
    private readonly TimeProvider _time;
    private readonly RecorderLog _log;
    private readonly byte[] _current = new byte[VdFaceState.Size];
    private readonly byte[] _previous = new byte[VdFaceState.Size];
    private readonly long _idleTicks;
    private readonly long _keepaliveTicks;
    private readonly long _checkpointTicks;
    private readonly long _statusTicks;
    private readonly long _micRetryMinTicks;
    private readonly long _micRetryMaxTicks;

    private bool _hasPrevious;
    private SessionWriter? _session;
    private long _lastChange;
    private long _lastWrite;
    private long _lastCheckpoint;
    private long _lastStatus;
    private bool _silenceWarned;
    private bool _micLive;
    private long _micOpenedAt;
    private long _micRetryAt = long.MinValue;
    private long _micRetryDelay;
    private string _micError = "mic unavailable";

    public RecorderCoordinator(
        IFaceStateSource face,
        IAudioSource audio,
        RecorderOptions options,
        TimeProvider time,
        RecorderLog log)
    {
        _face = face;
        _audio = audio;
        _options = options;
        _time = time;
        _log = log;
        _idleTicks = ToTicks(options.IdleTimeout);
        _keepaliveTicks = ToTicks(options.KeepaliveInterval);
        _checkpointTicks = ToTicks(options.CheckpointInterval);
        _statusTicks = ToTicks(options.StatusInterval);
        _micRetryMinTicks = ToTicks(MicRetryMin);
        _micRetryMaxTicks = ToTicks(MicRetryMax);
        _micRetryDelay = _micRetryMinTicks;
    }

    public RecorderState State { get; private set; } = RecorderState.WaitingForVr;

    public string? CurrentSessionDirectory => _session?.Directory;

    public SessionSummary? LastClosed { get; private set; }

    public TimeSpan Step()
    {
        long now = _time.GetTimestamp();
        bool read = _face.TryRead(_current);
        bool changed = read && _hasPrevious && !_current.AsSpan().SequenceEqual(_previous);
        bool active = read && VdFaceState.FromBytes(_current).IsTrackingActive();

        TimeSpan next = State == RecorderState.Recording
            ? StepRecording(now, active, changed)
            : StepWaiting(now, active, changed);

        _hasPrevious = read;
        if (read)
        {
            _current.CopyTo(_previous, 0);
        }

        return next;
    }

    public void Shutdown()
    {
        if (_session is not null)
        {
            Abort("stopped");
        }

        _face.Reset();
    }

    public void Abort(string reason)
    {
        if (_session is null)
        {
            return;
        }

        string directory = _session.Directory;
        try
        {
            CloseSession(_time.GetTimestamp(), reason);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            _log.Error($"could not finish {directory}: {ex.Message}");
            DropSession();
        }
    }

    public void Dispose() => Shutdown();

    private TimeSpan StepWaiting(long now, bool active, bool changed)
    {
        if (active && changed)
        {
            StartSession(now);
            return _options.PollInterval;
        }

        _face.Reset();
        return _options.WaitPollInterval;
    }

    private TimeSpan StepRecording(long now, bool active, bool changed)
    {
        SessionWriter session = _session!;
        string? fault = _audio.TakeFault();
        if (fault is not null)
        {
            return RestartAfterMicFault(session, now, active, fault);
        }

        if (!_micLive && active && now >= _micRetryAt)
        {
            if (_audio.IsAvailable())
            {
                CloseSession(now, "mic is back");
                StartSession(now);
                return _options.PollInterval;
            }

            ScheduleMicRetry(now);
        }

        if (active && changed)
        {
            session.WriteFrame(now, _current);
            session.LastChangeTicks = now;
            _lastChange = now;
            _lastWrite = now;
        }
        else if (active && now - _lastWrite >= _keepaliveTicks)
        {
            session.WriteFrame(now, _current);
            _lastWrite = now;
        }

        if (now - _lastChange >= _idleTicks)
        {
            CloseSession(now, "tracking idle");
            _face.Reset();
            return _options.WaitPollInterval;
        }

        if (now - _lastCheckpoint >= _checkpointTicks)
        {
            session.Checkpoint(_time.GetLocalNow(), now);
            _lastCheckpoint = now;
        }

        if (now - _lastStatus >= _statusTicks)
        {
            ReportStatus(session, now);
            _lastStatus = now;
        }

        return _options.PollInterval;
    }

    private TimeSpan RestartAfterMicFault(SessionWriter session, long now, bool active, string fault)
    {
        session.AudioError = fault;
        session.AudioDisconnectReason = fault;
        _micError = fault;
        if (now - _micOpenedAt >= _micRetryMaxTicks)
        {
            _micRetryDelay = _micRetryMinTicks;
            _micRetryAt = now;
        }
        else
        {
            ScheduleMicRetry(now);
        }

        CloseSession(now, "mic disconnected");
        if (active)
        {
            StartSession(now);
            return _options.PollInterval;
        }

        _face.Reset();
        return _options.WaitPollInterval;
    }

    private void StartSession(long now)
    {
        var session = SessionWriter.Create(
            _options.DataDirectory,
            _time.GetLocalNow(),
            now,
            _time.TimestampFrequency);
        _session = session;
        State = RecorderState.Recording;
        _lastChange = now;
        _lastWrite = now;
        _lastCheckpoint = now;
        _lastStatus = now;
        _silenceWarned = false;
        session.WriteFrame(now, _current);
        OpenMic(session, now);
        session.Checkpoint(_time.GetLocalNow(), now);
        _log.Info($"face tracking active, recording to {session.Directory}");
    }

    private void OpenMic(SessionWriter session, long now)
    {
        if (now < _micRetryAt)
        {
            session.AudioError = _micError;
            return;
        }

        try
        {
            session.MicDevice = _audio.Start(session);
            _micLive = true;
            _micOpenedAt = now;
        }
        catch (Exception ex) when (ex is InvalidOperationException or COMException or IOException or UnauthorizedAccessException)
        {
            session.AudioError = ex.Message;
            _micError = ex.Message;
            ScheduleMicRetry(now);
            _log.Error($"mic failed, recording face only and retrying: {ex.Message}");
        }
    }

    private void ScheduleMicRetry(long now)
    {
        _micRetryAt = now + _micRetryDelay;
        _micRetryDelay = Math.Min(_micRetryDelay * 2, _micRetryMaxTicks);
    }

    private void CloseSession(long now, string reason)
    {
        SessionWriter session = _session!;
        StopMic();
        _session = null;
        State = RecorderState.WaitingForVr;
        using SessionWriter closing = session;
        SessionSummary summary = session.Close(_time.GetLocalNow(), now, _options.MinSessionSeconds);
        LastClosed = summary;
        string line = string.Create(
            CultureInfo.InvariantCulture,
            $"{summary.DurationS:0.0} s, {summary.FrameCount} frames, {summary.AudioSamples / (double)AudioFormat.SampleRate:0.0} s audio");
        if (summary.DiscardReason is null)
        {
            _log.Info(string.Create(
                CultureInfo.InvariantCulture,
                $"session saved ({reason}): {line}, speech {summary.SpeechActiveRatio * 100:0}%"));
        }
        else
        {
            _log.Info($"session dropped ({reason}, {summary.DiscardReason}): {line}");
        }
    }

    private void DropSession()
    {
        SessionWriter? session = _session;
        StopMic();
        _session = null;
        State = RecorderState.WaitingForVr;
        try
        {
            session?.Dispose();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ObjectDisposedException)
        {
            _log.Error($"could not release session files: {ex.Message}");
        }

        _face.Reset();
    }

    private void StopMic()
    {
        _audio.Stop();
        _ = _audio.TakeFault();
        _micLive = false;
    }

    private void ReportStatus(SessionWriter session, long now)
    {
        SessionSummary summary = session.Snapshot(_time.GetLocalNow(), now);
        double faceShare = summary.FrameCount == 0 ? 0.0 : summary.ValidFaceFrames / (double)summary.FrameCount;
        _log.Info(string.Create(
            CultureInfo.InvariantCulture,
            $"recording {TimeSpan.FromSeconds(summary.DurationS):hh\\:mm\\:ss}, {summary.FrameCount} frames ({faceShare * 100:0}% face), mic {session.RecentDbfs:0} dBFS, speech {summary.SpeechActiveRatio * 100:0}%"));
        if (!_silenceWarned && summary.AudioError is null && summary.RmsDbfsMean < SilentMicDbfs)
        {
            _silenceWarned = true;
            _log.Warn($"mic \"{summary.MicDevice}\" looks silent. Check it isn't muted, or pick another with --device");
        }
    }

    private long ToTicks(TimeSpan span) => (long)(span.TotalSeconds * _time.TimestampFrequency);
}
