using System.Runtime.InteropServices;
using SyntheticFaceTracking.FaceModule.Eye.Capture;
using SyntheticFaceTracking.FaceModule.Eye.Oculomotor;
using SyntheticFaceTracking.FaceModule.Eye.Vision;

namespace SyntheticFaceTracking.FaceModule.Eye;

internal sealed class EyeStream : IDisposable
{
    private const int ActiveCaptureIntervalMs = 33;
    private const int NoWindowIntervalMs = 1000;
    private const int FaultIntervalMs = 250;
    private const int StopJoinTimeoutMs = 1500;

    private readonly Lock _gate = new();
    private readonly Func<IScreenFrameSource> _openScreen;
    private readonly TimeProvider _time;
    private readonly StereoLayoutDetector _stereo = new();
    private readonly MotionSaliencyAnalyzer _saliency = new();
    private readonly FaceAnchorDetector _legacyFaceDetector = new();
    private readonly EyeFaceDetector? _neuralFaceDetector;
    private readonly IOpenVrPoseSource? _poseSource;
    private readonly AttentionTracker _attention;
    private readonly OculomotorController _oculomotor;
    private readonly SalientCluster[] _clusters = new SalientCluster[MotionSaliencyAnalyzer.MaxClusters];
    private readonly FaceAnchor[] _faces = new FaceAnchor[FaceAnchorDetector.MaxFaces];
    private readonly float[] _currRgb = new float[FrameGeometry.RgbFloatCount];

    private ImagePyramid _prevPyramid = new();
    private ImagePyramid _currPyramid = new();
    private bool _hasPrevFrame;
    private long _lastCaptureAt;
    private long _lastSampleAt;
    private float _gazeNormX;
    private float _gazeNormY;
    private AttentionCommand _latestCommand = AttentionCommand.Resting;
    private EyePose _currentPose = EyePose.Neutral;
    private int _settled = 1;
    private bool _running;
    private bool _disposed;
    private bool _poseDisposed;
    private Action? _cancelCapture;
    private Thread? _captureThread;

    public EyeStream(
        Func<IScreenFrameSource> openScreen,
        TimeProvider time,
        float sensitivity = 1.0f,
        bool idleLookEnabled = true,
        uint seed = 0x5EEDFACE,
        float expressionStrength = 1.0f,
        EyeFaceModel? eyeFaceModel = null,
        IOpenVrPoseSource? poseSource = null)
    {
        _openScreen = openScreen;
        _time = time;
        _neuralFaceDetector = eyeFaceModel is not null ? new EyeFaceDetector(eyeFaceModel) : null;
        _poseSource = poseSource;
        _attention = new AttentionTracker(sensitivity, idleLookEnabled, seed);
        _oculomotor = new OculomotorController(seed ^ 0x6B8B4567u, expressionStrength);
        long now = time.GetTimestamp();
        _lastCaptureAt = now;
        _lastSampleAt = now;
    }

    public bool IsSettled => Volatile.Read(ref _settled) != 0;

    public bool IsRunning => Volatile.Read(ref _running);

    public bool IsFastMotion => _oculomotor.IsInFastMotion;

    public void Start()
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_running)
            {
                Volatile.Write(ref _running, true);
                if (_captureThread is null)
                {
                    StartWorker();
                }
            }
        }
    }

    public void Stop() => Stop(disposing: false);

    public void Dispose() => Stop(disposing: true);

    private void Stop(bool disposing)
    {
        Thread? worker;
        lock (_gate)
        {
            bool wasDisposed = _disposed;
            _disposed |= disposing;
            if (!_running)
            {
                if (!disposing || wasDisposed)
                {
                    return;
                }

                if (_captureThread is not null)
                {
                    _cancelCapture?.Invoke();
                }

                worker = _captureThread;
            }
            else
            {
                Volatile.Write(ref _running, false);
                _latestCommand = AttentionCommand.Resting;
                _cancelCapture?.Invoke();
                worker = _captureThread;
            }
        }

        bool workerExited = worker is null || worker.Join(StopJoinTimeoutMs);
        if (disposing && workerExited)
        {
            bool disposePose;
            lock (_gate)
            {
                disposePose = _captureThread is null && !_poseDisposed;
                if (disposePose)
                {
                    _poseDisposed = true;
                }
            }

            if (disposePose)
            {
                _poseSource?.Dispose();
            }
        }
    }

    private void StartWorker()
    {
        _hasPrevFrame = false;
        _stereo.Reset();
        _saliency.Reset();
        _attention.Reset();
        long now = _time.GetTimestamp();
        if (_oculomotor.IsSettled)
        {
            _oculomotor.Reset();
            _lastSampleAt = now;
        }

        _lastCaptureAt = now;

        var thread = new Thread(CaptureLoop)
        {
            IsBackground = true,
            Name = "SyntheticEyeCapture",
            Priority = ThreadPriority.BelowNormal,
        };
        _captureThread = thread;
        thread.Start();
    }

    public EyePose Sample(VoiceContext voice)
    {
        lock (_gate)
        {
            long now = _time.GetTimestamp();
            TimeSpan elapsed = _time.GetElapsedTime(_lastSampleAt, now);
            if (elapsed < TimeSpan.Zero)
            {
                elapsed = TimeSpan.Zero;
            }

            _lastSampleAt = now;
            AttentionCommand command = _latestCommand;
            if (command.SceneCutOccurred)
            {
                _latestCommand = _latestCommand with { SceneCutOccurred = false };
            }

            _currentPose = _oculomotor.Step(command, voice, (float)elapsed.TotalSeconds);
            _gazeNormX = _oculomotor.CurrentGazeX;
            _gazeNormY = _oculomotor.CurrentGazeY;
            Volatile.Write(ref _settled, command.IsResting && _oculomotor.IsSettled ? 1 : 0);
            return _currentPose;
        }
    }

    internal CaptureStatus StepCaptureOnce(IScreenFrameSource source, CancellationToken cancellationToken)
    {
        long now = _time.GetTimestamp();
        float dt = Math.Clamp((float)_time.GetElapsedTime(_lastCaptureAt, now).TotalSeconds, 0.01f, 0.5f);
        _lastCaptureAt = now;
        CaptureStatus status = CaptureFrame(source, out CapturedFrameInfo info);
        AttentionCommand command;
        switch (status)
        {
            case CaptureStatus.Captured:
                command = ProcessCapturedFrame(info, dt);
                break;
            case CaptureStatus.Unchanged:
                command = _attention.OnUnchanged(info, dt);
                break;
            case CaptureStatus.NoWindow:
            case CaptureStatus.Faulted:
            default:
                _hasPrevFrame = false;
                _stereo.Reset();
                _saliency.Reset();
                command = _attention.OnNoWindow(dt);
                break;
        }

        lock (_gate)
        {
            if (cancellationToken.IsCancellationRequested)
            {
                return status;
            }

            _latestCommand = command;
            if (!command.IsResting)
            {
                Volatile.Write(ref _settled, 0);
            }
        }

        return status;
    }

    private void CaptureLoop()
    {
        using var cts = new CancellationTokenSource();
        lock (_gate)
        {
            if (!_running)
            {
                _captureThread = null;
                return;
            }

            _cancelCapture = cts.Cancel;
        }

        CancellationToken cancellationToken = cts.Token;
        try
        {
            TrySetPerMonitorDpiAwareness();
            while (!cancellationToken.IsCancellationRequested)
            {
                IScreenFrameSource? screen = TryOpenScreen(cancellationToken);
                if (screen is null)
                {
                    if (cancellationToken.WaitHandle.WaitOne(FaultIntervalMs))
                    {
                        break;
                    }

                    continue;
                }

                using (screen)
                {
                    RunScreenCapture(screen, cancellationToken);
                }
            }
        }
        finally
        {
            bool disposePose = false;
            lock (_gate)
            {
                _captureThread = null;
                _cancelCapture = null;
                if (_disposed && !_poseDisposed)
                {
                    _poseDisposed = true;
                    disposePose = true;
                }
                else if (_running && !_disposed)
                {
                    StartWorker();
                }
            }

            if (disposePose)
            {
                _poseSource?.Dispose();
            }
        }
    }

    private IScreenFrameSource? TryOpenScreen(CancellationToken cancellationToken)
    {
        try
        {
            return _openScreen();
        }
        catch (Exception ex) when (ex is ExternalException or IOException or InvalidOperationException or UnauthorizedAccessException)
        {
            PublishFault(cancellationToken);
            return null;
        }
    }

    private void RunScreenCapture(IScreenFrameSource screen, CancellationToken cancellationToken)
    {
        long nextTick = _time.GetTimestamp();
        while (!cancellationToken.IsCancellationRequested)
        {
            CaptureStatus status;
            try
            {
                status = StepCaptureOnce(screen, cancellationToken);
            }
            catch (Exception ex) when (ex is ExternalException or IOException or InvalidOperationException or UnauthorizedAccessException)
            {
                PublishFault(cancellationToken);
                status = CaptureStatus.Faulted;
            }

            int intervalMs = status switch
            {
                CaptureStatus.NoWindow => NoWindowIntervalMs,
                CaptureStatus.Faulted => FaultIntervalMs,
                CaptureStatus.Unchanged or CaptureStatus.Captured => ActiveCaptureIntervalMs,
                _ => ActiveCaptureIntervalMs,
            };

            long now = _time.GetTimestamp();
            int waitMs;
            if (status is CaptureStatus.Captured or CaptureStatus.Unchanged)
            {
                long intervalTicks = (long)(intervalMs * (_time.TimestampFrequency / 1000.0));
                nextTick += intervalTicks;
                double remainingMs = _time.GetElapsedTime(now, nextTick).TotalMilliseconds;
                if (remainingMs <= 0.0 || remainingMs > intervalMs * 2.0)
                {
                    nextTick = now;
                    waitMs = 1;
                }
                else
                {
                    waitMs = Math.Clamp((int)Math.Ceiling(remainingMs), 1, intervalMs);
                }
            }
            else
            {
                nextTick = now;
                waitMs = intervalMs;
            }

            if (cancellationToken.WaitHandle.WaitOne(waitMs))
            {
                return;
            }
        }
    }

    private void PublishFault(CancellationToken cancellationToken)
    {
        _hasPrevFrame = false;
        _stereo.Reset();
        _saliency.Reset();
        AttentionCommand command = _attention.OnNoWindow(FaultIntervalMs / 1000.0f);
        lock (_gate)
        {
            if (!cancellationToken.IsCancellationRequested)
            {
                _latestCommand = command;
            }
        }
    }

    private static void TrySetPerMonitorDpiAwareness()
    {
        try
        {
            _ = Win32CaptureNative.SetThreadDpiAwarenessContext(Win32CaptureNative.DpiAwarenessContextPerMonitorAwareV2);
        }
        catch (EntryPointNotFoundException)
        {
            return;
        }
    }

    private AttentionCommand ProcessCapturedFrame(CapturedFrameInfo info, float dt)
    {
        bool isStereo = _stereo.UpdateInPlace(_currPyramid.Level0Writable, info.SourceWidth, info.SourceHeight);
        if (isStereo && _neuralFaceDetector is not null)
        {
            StereoLayoutDetector.ExpandRightHalfRgbInPlace(_currRgb);
        }

        _currPyramid.UpdateFromLevel0();

        if (!_hasPrevFrame)
        {
            SwapPyramids();
            _hasPrevFrame = true;
            return _attention.OnUnchanged(info, dt);
        }

        float gazeX;
        float gazeY;
        lock (_gate)
        {
            gazeX = _gazeNormX;
            gazeY = _gazeNormY;
        }

        OpenVrPose vrPose = _poseSource?.Sample(info.SourceWidth, info.SourceHeight) ?? OpenVrPose.None;
        EgoMotionEstimate ego = EgoMotionEstimator.Estimate(_prevPyramid, _currPyramid);
        VisionFrameResult vision = _saliency.Analyze(
            _prevPyramid.Level0,
            _currPyramid.Level0,
            ego,
            dt,
            gazeX,
            gazeY,
            isStereo,
            _clusters);
        int faceCount = ego.IsSceneCut
            ? 0
            : _neuralFaceDetector is not null
                ? _neuralFaceDetector.Detect(_currRgb, _faces)
                : _legacyFaceDetector.Detect(_currPyramid.Level1, _faces);

        SwapPyramids();
        return _attention.Update(info, vision, _clusters.AsSpan(0, vision.ClusterCount), _faces.AsSpan(0, faceCount), vrPose, dt);
    }

    private CaptureStatus CaptureFrame(IScreenFrameSource source, out CapturedFrameInfo info) =>
        _neuralFaceDetector is not null
            ? source.TryCapture(_currPyramid.Level0Writable, _currRgb, out info)
            : source.TryCapture(_currPyramid.Level0Writable, out info);

    private void SwapPyramids() => (_prevPyramid, _currPyramid) = (_currPyramid, _prevPyramid);
}
