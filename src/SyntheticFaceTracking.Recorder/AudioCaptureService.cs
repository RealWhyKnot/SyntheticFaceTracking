using System.Runtime.InteropServices;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace SyntheticFaceTracking.Recorder;

internal sealed class AudioCaptureService : IAudioSource
{
    private const int CaptureBufferMilliseconds = 100;
    private static readonly TimeSpan StopTimeout = TimeSpan.FromSeconds(3);

    private readonly string? _deviceFilter;
    private readonly TimeProvider _time;
    private readonly IAudioLog _log;
    private readonly Lock _gate = new();
    private readonly Lock _stopGate = new();
    private readonly ManualResetEventSlim _stopped = new(initialState: true);

    private MMDevice? _device;
    private WasapiRecorder? _capture;
    private CaptureDataAvailableHandler? _dataHandler;
    private MonoResampler? _resampler;
    private IAudioSink? _sink;
    private string? _fault;
    private bool _disposed;

    public AudioCaptureService(string? deviceFilter, TimeProvider time, IAudioLog log)
    {
        _deviceFilter = deviceFilter;
        _time = time;
        _log = log;
    }

    public string Start(IAudioSink sink)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
        }

        Stop();
        _ = TakeFault();
        MMDevice device = CaptureDevices.Resolve(_deviceFilter)
            ?? throw new InvalidOperationException(_deviceFilter is null
                ? "no default capture device"
                : $"no active capture device matches \"{_deviceFilter}\"");
        string deviceName = CaptureDevices.TryGetFriendlyName(device);
        lock (_gate)
        {
            if (_disposed)
            {
                device.Dispose();
                throw new ObjectDisposedException(nameof(AudioCaptureService));
            }

            _device = device;
        }

        WasapiRecorder capture;
        string mode = "event-driven";
        try
        {
            capture = Begin(device, sink, eventSync: true);
        }
        catch (Exception ex) when (ex is COMException or InvalidOperationException or ArgumentException or UnauthorizedAccessException or NotSupportedException)
        {
            _log.Warn($"mic \"{deviceName}\" refused event-driven capture ({ex.Message}), polling instead");
            mode = "polling";
            try
            {
                capture = Begin(device, sink, eventSync: false);
            }
            catch (Exception retry) when (retry is COMException or InvalidOperationException or ArgumentException or UnauthorizedAccessException or NotSupportedException)
            {
                Stop();
                throw new InvalidOperationException(retry.Message, retry);
            }
        }

        _log.Info($"mic \"{deviceName}\" capturing at {capture.WaveFormat} ({mode})");
        return deviceName;
    }

    public void Stop()
    {
        lock (_stopGate)
        {
            StopLocked();
        }
    }

    public bool IsAvailable()
    {
        using MMDevice? device = CaptureDevices.Resolve(_deviceFilter);
        return device is not null;
    }

    public string? TakeFault() => Interlocked.Exchange(ref _fault, value: null);

    public void Dispose()
    {
        lock (_stopGate)
        {
            StopLocked();
            lock (_gate)
            {
                if (_disposed)
                {
                    return;
                }

                _disposed = true;
                _stopped.Dispose();
            }
        }
    }

    private void StopLocked()
    {
        WasapiRecorder? capture;
        CaptureDataAvailableHandler? dataHandler;
        MMDevice? device;
        lock (_gate)
        {
            capture = _capture;
            dataHandler = _dataHandler;
            device = _device;
            _capture = null;
            _dataHandler = null;
            _device = null;
            _resampler = null;
            _sink = null;
        }

        if (capture is not null)
        {
            if (capture.CaptureState != CaptureState.Stopped)
            {
                capture.StopRecording();
                if (!_stopped.Wait(StopTimeout))
                {
                    _log.Warn("mic did not stop within 3 s");
                }
            }

            Detach(capture, dataHandler);
        }

        device?.Dispose();
    }

    private WasapiRecorder Begin(MMDevice device, IAudioSink sink, bool eventSync)
    {
        WasapiRecorderBuilder builder = new WasapiRecorderBuilder()
            .WithDevice(device)
            .WithBufferLength(CaptureBufferMilliseconds);
        builder = eventSync ? builder.WithEventSync() : builder.WithPollingSync();
        WasapiRecorder capture = builder.Build();
        MonoResampler resampler;
        try
        {
            resampler = new MonoResampler(capture.WaveFormat, AudioFormat.SampleRate);
        }
        catch
        {
            capture.Dispose();
            throw;
        }

        void HandleData(ReadOnlySpan<byte> buffer, AudioClientBufferFlags flags, long devicePosition, long qpcPosition) =>
            OnDataAvailable(capture, buffer, flags);

        CaptureDataAvailableHandler dataHandler = HandleData;
        lock (_gate)
        {
            if (_disposed)
            {
                capture.Dispose();
                throw new ObjectDisposedException(nameof(AudioCaptureService));
            }

            _capture = capture;
            _dataHandler = dataHandler;
            _resampler = resampler;
            _sink = sink;
            _stopped.Reset();
        }

        capture.DataAvailable += dataHandler;
        capture.RecordingStopped += OnRecordingStopped;
        try
        {
            capture.StartRecording();
            return capture;
        }
        catch (Exception ex) when (ex is COMException or InvalidOperationException or ArgumentException or UnauthorizedAccessException or NotSupportedException)
        {
            lock (_gate)
            {
                _capture = null;
                _dataHandler = null;
                _resampler = null;
                _sink = null;
                if (!_disposed)
                {
                    _stopped.Set();
                }
            }

            Detach(capture, dataHandler);
            throw;
        }
    }

    private void Detach(WasapiRecorder capture, CaptureDataAvailableHandler? dataHandler)
    {
        if (dataHandler is not null)
        {
            capture.DataAvailable -= dataHandler;
        }

        capture.RecordingStopped -= OnRecordingStopped;
        capture.Dispose();
    }

    private void OnDataAvailable(WasapiRecorder source, ReadOnlySpan<byte> buffer, AudioClientBufferFlags flags)
    {
        if (buffer.IsEmpty)
        {
            return;
        }

        long now = _time.GetTimestamp();
        lock (_gate)
        {
            if (_resampler is null || _sink is null || !ReferenceEquals(source, _capture))
            {
                return;
            }

            ReadOnlySpan<float> samples = (flags & AudioClientBufferFlags.Silent) != AudioClientBufferFlags.None
                ? _resampler.ProcessSilence(buffer.Length)
                : _resampler.Process(buffer);
            if (samples.IsEmpty)
            {
                return;
            }

            long pending = (long)(_resampler.PendingSeconds * _time.TimestampFrequency);
            _sink.WriteAudio(samples, now - pending);
        }
    }

    private void OnRecordingStopped(object? sender, StoppedEventArgs args)
    {
        bool unexpected;
        lock (_gate)
        {
            unexpected = sender is not null && ReferenceEquals(sender, _capture);
            if (!_disposed)
            {
                _stopped.Set();
            }
        }

        if (unexpected)
        {
            string reason = args.Exception?.Message ?? "the mic stopped sending audio";
            _ = Interlocked.Exchange(ref _fault, reason);
            _log.Warn($"mic disconnected: {reason}");
        }
        else if (args.Exception is not null)
        {
            _log.Warn($"mic stopped with error: {args.Exception.Message}");
        }
    }
}
