using SyntheticFaceTracking.FaceModule.Eye.Capture;

namespace SyntheticFaceTracking.FaceModule.Eye;

internal sealed class VrViewPromptCoordinator : IDisposable
{
    private const int StopJoinTimeoutMs = 1500;
    private static readonly TimeSpan DefaultGraceDelay = TimeSpan.FromSeconds(3);

    private readonly Lock _gate = new();
    private readonly IVrViewPrompt _prompt;
    private readonly Func<bool> _tryOpenVrView;
    private readonly TimeProvider _time;
    private readonly bool _enabled;
    private readonly Func<bool> _isDismissedPermanently;
    private readonly Action _saveDismissedPermanently;
    private readonly Action<string>? _logInfo;
    private readonly Action<string>? _logWarn;
    private readonly TimeSpan _graceDelay;

    private long _fallbackSince;
    private bool _checkedPersistedDismissal;
    private bool _promptedThisSession;
    private bool _disposed;
    private CancellationTokenSource? _activePromptCts;
    private Thread? _promptThread;
    private TaskCompletionSource _promptIdle = CreateCompletedSource();

    public VrViewPromptCoordinator(
        IVrViewPrompt prompt,
        Func<bool> tryOpenVrView,
        TimeProvider time,
        bool enabled,
        Func<bool> isDismissedPermanently,
        Action saveDismissedPermanently,
        Action<string>? logInfo = null,
        Action<string>? logWarn = null,
        TimeSpan? graceDelay = null)
    {
        _prompt = prompt;
        _tryOpenVrView = tryOpenVrView;
        _time = time;
        _enabled = enabled;
        _isDismissedPermanently = isDismissedPermanently;
        _saveDismissedPermanently = saveDismissedPermanently;
        _logInfo = logInfo;
        _logWarn = logWarn;
        _graceDelay = graceDelay ?? DefaultGraceDelay;
    }

    public bool HasPromptedThisSession
    {
        get
        {
            lock (_gate)
            {
                return _promptedThisSession;
            }
        }
    }

    public void Observe(CaptureStatus status, CapturedFrameInfo info, OpenVrPose vrPose)
    {
        if (!EvaluateSample(status, info, vrPose, out CancellationTokenSource? ctsToCancel, out bool shouldCheckPersisted))
        {
            if (ctsToCancel is not null)
            {
                TryCancel(ctsToCancel);
            }

            return;
        }

        bool dismissedPermanently = shouldCheckPersisted && _isDismissedPermanently();
        if (TryStartPrompt(shouldCheckPersisted, dismissedPermanently))
        {
            _logWarn?.Invoke("SteamVR is running without VR View open; eye tracking is using the VRChat window. Open SteamVR VR View or turn on VRChat Steadycam for better eye tracking.");
        }
    }

    private bool EvaluateSample(
        CaptureStatus status,
        CapturedFrameInfo info,
        OpenVrPose vrPose,
        out CancellationTokenSource? ctsToCancel,
        out bool shouldCheckPersisted)
    {
        ctsToCancel = null;
        shouldCheckPersisted = false;

        lock (_gate)
        {
            if (_disposed)
            {
                return false;
            }

            if ((info.WindowFound && info.WindowKind == CaptureWindowKind.SteamVrView) || !vrPose.HasHmd)
            {
                _fallbackSince = 0;
                ctsToCancel = _activePromptCts;
                return false;
            }

            if (!_enabled || _promptedThisSession)
            {
                return false;
            }

            if (status is not (CaptureStatus.Captured or CaptureStatus.Unchanged)
                || !info.WindowFound
                || info.WindowKind != CaptureWindowKind.VrChat)
            {
                _fallbackSince = 0;
                return false;
            }

            shouldCheckPersisted = !_checkedPersistedDismissal;
            return true;
        }
    }

    private bool TryStartPrompt(bool shouldCheckPersisted, bool dismissedPermanently)
    {
        long now = _time.GetTimestamp();
        lock (_gate)
        {
            if (_disposed || !_enabled || _promptedThisSession)
            {
                return false;
            }

            if (shouldCheckPersisted)
            {
                _checkedPersistedDismissal = true;
                if (dismissedPermanently)
                {
                    _promptedThisSession = true;
                    return false;
                }
            }

            if (_fallbackSince == 0)
            {
                _fallbackSince = now;
            }

            if (_time.GetElapsedTime(_fallbackSince, now) < _graceDelay)
            {
                return false;
            }

            _promptedThisSession = true;
            var ctsToStart = new CancellationTokenSource();
            _activePromptCts = ctsToStart;
            _promptIdle = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            var thread = new Thread(() => RunPrompt(ctsToStart))
            {
                IsBackground = true,
                Name = "SyntheticVrViewPrompt",
            };
            thread.SetApartmentState(ApartmentState.STA);
            _promptThread = thread;
            thread.Start();
            return true;
        }
    }

    public void CancelActivePrompt()
    {
        CancellationTokenSource? cts;
        lock (_gate)
        {
            _fallbackSince = 0;
            cts = _activePromptCts;
        }

        if (cts is not null)
        {
            TryCancel(cts);
        }
    }

    public Task WaitForPromptIdleAsync(CancellationToken cancellationToken)
    {
        Task idleTask;
        lock (_gate)
        {
            idleTask = _promptIdle.Task;
        }

        return idleTask.WaitAsync(cancellationToken);
    }

    public void Dispose()
    {
        CancellationTokenSource? cts;
        Thread? thread;
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            cts = _activePromptCts;
            thread = _promptThread;
        }

        if (cts is not null)
        {
            TryCancel(cts);
        }

        if (thread is not null && thread != Thread.CurrentThread)
        {
            _ = thread.Join(StopJoinTimeoutMs);
        }

        CancellationTokenSource? leftoverCts;
        lock (_gate)
        {
            leftoverCts = _promptThread is null ? _activePromptCts : null;
            if (leftoverCts is not null)
            {
                _activePromptCts = null;
            }
        }

        leftoverCts?.Dispose();
    }

    private void RunPrompt(CancellationTokenSource cts)
    {
        try
        {
            VrViewPromptResult result = _prompt.Show(cts.Token);
            bool aborted;
            lock (_gate)
            {
                aborted = _disposed || cts.IsCancellationRequested;
            }

            if (aborted)
            {
                return;
            }

            if (result.DontShowAgain)
            {
                _saveDismissedPermanently();
                _logInfo?.Invoke("VR View eye tracking reminder dismissed permanently");
            }

            if (result.Action == VrViewPromptAction.OpenSteamVrView)
            {
                if (_tryOpenVrView())
                {
                    _logInfo?.Invoke("requested SteamVR to open VR View");
                }
                else
                {
                    _logWarn?.Invoke("could not open SteamVR VR View automatically; open it from the SteamVR menu -> Display VR View");
                }
            }
        }
        finally
        {
            TaskCompletionSource idle;
            lock (_gate)
            {
                if (ReferenceEquals(_activePromptCts, cts))
                {
                    _activePromptCts = null;
                }

                _promptThread = null;
                idle = _promptIdle;
            }

            cts.Dispose();
            idle.TrySetResult();
        }
    }

    private static void TryCancel(CancellationTokenSource cts)
    {
        try
        {
            cts.Cancel();
        }
        catch (ObjectDisposedException)
        {
            return;
        }
    }

    private static TaskCompletionSource CreateCompletedSource()
    {
        var source = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        source.SetResult();
        return source;
    }
}
