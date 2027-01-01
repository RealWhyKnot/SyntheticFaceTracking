using System.Reflection;
using System.Runtime.InteropServices;
using SyntheticFaceTracking.FaceModule.Eye;
using SyntheticFaceTracking.FaceModule.Eye.Capture;
using SyntheticFaceTracking.FaceModule.Eye.Oculomotor;
using SyntheticFaceTracking.FaceModule.Eye.Vision;
using SyntheticFaceTracking.Recorder;
using VRCFaceTracking;
using VRCFaceTracking.Core.Library;

namespace SyntheticFaceTracking.FaceModule;

public sealed class SyntheticFaceModule : ExtTrackingModule, IDisposable
{
    private const string BaseModel = "base.sftm";
    private const string OverrideModel = "model.sftm";
    private const int ActiveSleepMs = 10;
    private const int SteadyEyeSleepMs = 16;
    private const int IdleSleepMs = 25;
    private const float EyeChangeDeadband = 0.0012f;
    private const float PupilChangeDeadband = 0.015f;
    private static readonly TimeSpan MicRetry = TimeSpan.FromSeconds(5);

    private readonly Lock _lifecycle = new();
    private readonly TimeProvider _time = TimeProvider.System;
    private Stream? _icon;
    private FaceStream? _stream;
    private ExpressionMapper? _mapper;
    private AudioCaptureService? _mic;
    private EyeStream? _eyeStream;
    private ModuleLog? _log;
    private EyePose _lastWrittenEyePose;
    private bool _listening;
    private bool _eyeActive;
    private bool _hasExpressionOutput;
    private bool _hasEyeOutput;
    private bool _hasWrittenEyePose;
    private long _retryAt;

    static SyntheticFaceModule()
    {
        EmbeddedLibraries.LoadAudio();
    }

    public override (bool SupportsEye, bool SupportsExpression) Supported => (true, true);

    public override (bool eyeSuccess, bool expressionSuccess) Initialize(bool eyeAvailable, bool expressionAvailable)
    {
        ReleaseResources();
        lock (_lifecycle)
        {
            try
            {
                ModuleInformation.Name = "Synthetic Face Tracking";
                _icon = Assembly.GetExecutingAssembly().GetManifestResourceStream("icon.png");
                ModuleInformation.StaticImages = _icon is null ? [] : [_icon];
                var log = new ModuleLog(Logger);
                _log = log;

                var settings = ModuleSettings.Load(ModuleSettings.Folder, out string? problem);
                if (problem is not null)
                {
                    log.Warn(problem);
                }

                bool useEye = eyeAvailable && settings.EyeTrackingEnabled;
                bool useExpression = expressionAvailable && settings.MouthTrackingEnabled;
                if (!useEye && !useExpression)
                {
                    return (false, false);
                }

                if (useExpression)
                {
                    FaceModel model = LoadModel(log);
                    VoiceEmotionModel? emotionModel = LoadEmotionModel(log);
                    _mapper = model.Mapper;
                    _stream = new FaceStream(model, _time, settings.ClampedExpressionStrength, emotionModel);
                    _mic = new AudioCaptureService(settings.Microphone, _time, log);
                    string emotionNote = emotionModel is not null ? ", 8-emotion voice engine" : string.Empty;
                    log.Info($"using the {model.Header.Name} model, {model.Header.Supported.Count(used => used)} of {model.Header.Outputs} mouth channels{emotionNote}");
                }

                if (useEye)
                {
                    _eyeStream = CreateEyeStream(settings, log);
                }

                return (useEye, useExpression);
            }
            catch
            {
                ReleaseResourcesLocked();
                throw;
            }
        }
    }

    public override void Update()
    {
        int sleepMs;
        lock (_lifecycle)
        {
            if (_stream is null && _eyeStream is null)
            {
                sleepMs = IdleSleepMs;
            }
            else
            {
                bool active = Status == ModuleState.Active;
                VoiceContext voice = UpdateExpression(active);
                bool eyeBusy = UpdateEye(active, voice);
                bool mouthBusy = _stream is not null && ((active && ModuleInformation.UsingExpression) || !_stream.IsSettled);

                sleepMs = mouthBusy || (eyeBusy && _eyeStream is not null && _eyeStream.IsFastMotion)
                    ? ActiveSleepMs
                    : eyeBusy
                        ? SteadyEyeSleepMs
                        : IdleSleepMs;
            }
        }

        Thread.Sleep(sleepMs);
    }

    public override void Teardown() => Dispose();

    public void Dispose() => ReleaseResources();

    private EyeStream CreateEyeStream(ModuleSettings settings, ModuleLog log)
    {
        var eyeFaceModel = EyeFaceModel.TryLoadEmbedded();
        var poseSource = new OpenVrPoseSource(_time);
        bool promptEnabled = settings.EyeVrViewPromptEnabled && string.IsNullOrWhiteSpace(settings.EyeTargetWindow);
        var promptCoordinator = new VrViewPromptCoordinator(
            new NativeVrViewTaskDialog(),
            poseSource.TryOpenVrView,
            _time,
            promptEnabled,
            () => settings.IsVrViewPromptDismissed(VrViewPromptState.Load(ModuleSettings.Folder)),
            () => _ = VrViewPromptState.SaveDismissed(ModuleSettings.Folder),
            log.Info,
            log.Warn);
        var eyeStream = new EyeStream(
            () => new WindowFrameCapture(_time, settings.EyeTargetWindow),
            _time,
            settings.ClampedEyeSensitivity,
            settings.EyeIdleLookEnabled,
            expressionStrength: settings.ClampedExpressionStrength,
            eyeFaceModel: eyeFaceModel,
            poseSource: poseSource,
            promptCoordinator: promptCoordinator,
            logInfo: log.Info);
        string faceMode = eyeFaceModel is not null ? "neural eye-face detector" : "heuristic fallback";
        log.Info($"screen-driven eye tracking enabled ({faceMode}, prefers SteamVR VR View over VRChat, optional OpenVR pose)");
        return eyeStream;
    }

    private void ReleaseResources()
    {
        lock (_lifecycle)
        {
            ReleaseResourcesLocked();
        }
    }

    private void ReleaseResourcesLocked()
    {
        ModuleInformation.StaticImages = [];
        try
        {
            _mic?.Dispose();
            _mic = null;
        }
        finally
        {
            try
            {
                _eyeStream?.Dispose();
                _eyeStream = null;
            }
            finally
            {
                _icon?.Dispose();
                _icon = null;
                _stream = null;
                _mapper = null;
                _log = null;
                _retryAt = 0;
                _listening = false;
                _eyeActive = false;
                _hasExpressionOutput = false;
                _hasEyeOutput = false;
                _hasWrittenEyePose = false;
            }
        }
    }

    private VoiceContext UpdateExpression(bool moduleActive)
    {
        if (_stream is null || _mapper is null || _mic is null)
        {
            return default;
        }

        bool wanted = moduleActive && ModuleInformation.UsingExpression;
        if (wanted)
        {
            KeepListening(_mic, _stream);
            _hasExpressionOutput = true;
        }
        else if (_listening)
        {
            StopListening(_mic, _stream);
        }

        if (!_hasExpressionOutput)
        {
            return default;
        }

        ReadOnlySpan<float> channels = _stream.Sample();
        VoiceEmotionState emotion = _stream.CurrentEmotion;
        _mapper.Write(channels, UnifiedTracking.Data.Shapes, emotion);
        if (!wanted && _stream.IsSettled)
        {
            _hasExpressionOutput = false;
            return default;
        }

        return _mapper.ExtractVoiceContext(channels, emotion);
    }

    private bool UpdateEye(bool moduleActive, VoiceContext voice)
    {
        if (_eyeStream is null)
        {
            return false;
        }

        bool wanted = moduleActive && ModuleInformation.UsingEye;
        if (wanted && !_eyeActive)
        {
            _eyeStream.Start();
            _eyeActive = true;
            _hasEyeOutput = true;
        }
        else if (!wanted && _eyeActive)
        {
            _eyeStream.Stop();
            _eyeActive = false;
        }

        if (!_hasEyeOutput)
        {
            return false;
        }

        EyePose pose = _eyeStream.Sample(voice);
        bool settlingOff = !wanted && _eyeStream.IsSettled;
        if (!_hasWrittenEyePose || settlingOff || EyePoseChangedEnough(in _lastWrittenEyePose, in pose))
        {
            EyeMapper.Write(in pose, UnifiedTracking.Data.Eye, UnifiedTracking.Data.Shapes);
            _lastWrittenEyePose = pose;
            _hasWrittenEyePose = true;
        }

        if (settlingOff)
        {
            _hasEyeOutput = false;
            _hasWrittenEyePose = false;
            return false;
        }

        return !_eyeStream.IsSettled;
    }

    private static bool EyePoseChangedEnough(in EyePose previousPose, in EyePose nextPose) =>
        MathF.Abs(previousPose.LeftGazeX - nextPose.LeftGazeX) >= EyeChangeDeadband
        || MathF.Abs(previousPose.LeftGazeY - nextPose.LeftGazeY) >= EyeChangeDeadband
        || MathF.Abs(previousPose.RightGazeX - nextPose.RightGazeX) >= EyeChangeDeadband
        || MathF.Abs(previousPose.LeftOpenness - nextPose.LeftOpenness) >= EyeChangeDeadband
        || MathF.Abs(previousPose.RightOpenness - nextPose.RightOpenness) >= EyeChangeDeadband
        || MathF.Abs(previousPose.PupilDiameterMm - nextPose.PupilDiameterMm) >= PupilChangeDeadband
        || MathF.Abs(previousPose.EyeWideLeft - nextPose.EyeWideLeft) >= EyeChangeDeadband
        || MathF.Abs(previousPose.EyeWideRight - nextPose.EyeWideRight) >= EyeChangeDeadband
        || MathF.Abs(previousPose.EyeSquintLeft - nextPose.EyeSquintLeft) >= EyeChangeDeadband
        || MathF.Abs(previousPose.EyeSquintRight - nextPose.EyeSquintRight) >= EyeChangeDeadband
        || MathF.Abs(previousPose.BrowInnerUpLeft - nextPose.BrowInnerUpLeft) >= EyeChangeDeadband
        || MathF.Abs(previousPose.BrowInnerUpRight - nextPose.BrowInnerUpRight) >= EyeChangeDeadband
        || MathF.Abs(previousPose.BrowOuterUpLeft - nextPose.BrowOuterUpLeft) >= EyeChangeDeadband
        || MathF.Abs(previousPose.BrowOuterUpRight - nextPose.BrowOuterUpRight) >= EyeChangeDeadband
        || MathF.Abs(previousPose.BrowLowererLeft - nextPose.BrowLowererLeft) >= EyeChangeDeadband
        || MathF.Abs(previousPose.BrowLowererRight - nextPose.BrowLowererRight) >= EyeChangeDeadband
        || MathF.Abs(previousPose.BrowPinchLeft - nextPose.BrowPinchLeft) >= EyeChangeDeadband;

    private static VoiceEmotionModel? LoadEmotionModel(ModuleLog log)
    {
        string folder = ModuleSettings.Folder;
        if (!string.IsNullOrWhiteSpace(folder) && Path.IsPathRooted(folder))
        {
            string custom = Path.Combine(folder, "voice_emotion.sftm");
            if (File.Exists(custom))
            {
                try
                {
                    using FileStream file = File.OpenRead(custom);
                    return VoiceEmotionModel.Load(file);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException)
                {
                    log.Warn($"could not use voice_emotion.sftm ({ex.Message}); falling back to the built-in emotion model");
                }
            }
        }

        return VoiceEmotionModel.TryLoadEmbedded();
    }

    private static FaceModel LoadModel(ModuleLog log)
    {
        string folder = ModuleSettings.Folder;
        if (!string.IsNullOrWhiteSpace(folder) && Path.IsPathRooted(folder))
        {
            string custom = Path.Combine(folder, OverrideModel);
            if (File.Exists(custom))
            {
                try
                {
                    using FileStream file = File.OpenRead(custom);
                    return FaceModel.Load(file);
                }
                catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException or NotSupportedException)
                {
                    log.Warn($"could not use {custom}, falling back to the base model: {ex.Message}");
                }
            }
        }

        using Stream embedded = Assembly.GetExecutingAssembly().GetManifestResourceStream(BaseModel)
            ?? throw new InvalidOperationException("the base model is missing from this build");
        return FaceModel.Load(embedded);
    }

    private void KeepListening(AudioCaptureService mic, FaceStream stream)
    {
        if (_listening && mic.TakeFault() is null)
        {
            return;
        }

        long now = _time.GetTimestamp();
        if (_listening)
        {
            StopListening(mic, stream);
            _retryAt = now + (long)(MicRetry.TotalSeconds * _time.TimestampFrequency);
        }

        if (now < _retryAt)
        {
            return;
        }

        try
        {
            _ = mic.Start(stream);
            _listening = true;
        }
        catch (Exception ex) when (ex is InvalidOperationException or COMException or IOException or UnauthorizedAccessException or NotSupportedException)
        {
            _log?.Warn($"mic failed, trying again in {MicRetry.TotalSeconds:0} s: {ex.Message}");
            _retryAt = now + (long)(MicRetry.TotalSeconds * _time.TimestampFrequency);
        }
    }

    private void StopListening(AudioCaptureService mic, FaceStream stream)
    {
        mic.Stop();
        stream.Reset();
        _listening = false;
    }
}
