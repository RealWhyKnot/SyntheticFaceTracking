using SyntheticFaceTracking.FaceModule.Eye.Vision;

namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

internal sealed class AttentionTracker
{
    private const float NoWindowRestDelaySec = 1.2f;
    private const float IdleStartDelaySec = 2.2f;
    private const float CursorActiveHoldSec = 2.0f;
    private const float CursorMoveThreshold = 0.004f;

    private const float MaxGazeX = 0.72f;
    private const float MaxGazeUp = 0.54f;
    private const float MaxGazeDown = 0.60f;

    private readonly TargetTrackTable _tracks = new();
    private readonly float _sensitivity;
    private readonly bool _idleLookEnabled;

    private uint _rngState;
    private int _lockedSlot = -1;
    private float _preferredDwellSec = 2.6f;
    private float _quietSec;
    private float _noWindowSec;
    private float _idleTimerSec;
    private float _idleTargetX;
    private float _idleTargetY = 0.04f;
    private float _lastLuminance = 0.45f;
    private float _stabilizationX;
    private float _stabilizationY;
    private float _turnLeadX;
    private float _turnLeadY;
    private float _arousal;
    private float _lastCursorX;
    private float _lastCursorY;
    private float _cursorActiveTimerSec;
    private bool _hasLastCursor;

    public AttentionTracker(float sensitivity = 1.0f, bool idleLookEnabled = true, uint seed = 0x5EEDFACE)
    {
        _sensitivity = Math.Clamp(sensitivity, 0.25f, 2.0f);
        _idleLookEnabled = idleLookEnabled;
        _rngState = seed == 0 ? 1u : seed;
        _idleTimerSec = NextRange(3.0f, 5.4f);
    }

    public void Reset()
    {
        _tracks.Clear();
        _lockedSlot = -1;
        _preferredDwellSec = 2.6f;
        _quietSec = 0.0f;
        _noWindowSec = 0.0f;
        _idleTimerSec = NextRange(3.0f, 5.4f);
        _lastLuminance = 0.45f;
        _stabilizationX = 0.0f;
        _stabilizationY = 0.0f;
        _turnLeadX = 0.0f;
        _turnLeadY = 0.0f;
        _arousal = 0.0f;
        _lastCursorX = 0.0f;
        _lastCursorY = 0.0f;
        _cursorActiveTimerSec = 0.0f;
        _hasLastCursor = false;
        _idleTargetX = 0.0f;
        _idleTargetY = 0.04f;
    }

    public AttentionCommand OnNoWindow(float deltaSeconds)
    {
        float dt = Math.Clamp(deltaSeconds, 0.005f, 0.5f);
        _noWindowSec += dt;
        DecayDynamics(dt);
        if (_noWindowSec >= NoWindowRestDelaySec)
        {
            _lockedSlot = -1;
            _tracks.Clear();
            return AttentionCommand.Resting;
        }

        return BuildIdleCommand(dt, 0.0f, 0.04f, 0.0f, sceneCut: false);
    }

    public AttentionCommand OnUnchanged(CapturedFrameInfo info, float deltaSeconds)
    {
        float dt = Math.Clamp(deltaSeconds, 0.005f, 0.5f);
        _noWindowSec = 0.0f;
        DecayDynamics(dt);

        if (UpdateMenuCursorActivity(info, dt))
        {
            return BuildMenuCommand(info);
        }

        _tracks.AgeWithoutDetections(ref _lockedSlot, dt);
        return SelectCommand(dt, 0.0f, 0.04f, 0.0f, sceneCut: false);
    }

    public AttentionCommand Update(
        CapturedFrameInfo info,
        VisionFrameResult vision,
        ReadOnlySpan<SalientCluster> clusters,
        float deltaSeconds) =>
        Update(info, vision, clusters, [], deltaSeconds);

    public AttentionCommand Update(
        CapturedFrameInfo info,
        VisionFrameResult vision,
        ReadOnlySpan<SalientCluster> clusters,
        ReadOnlySpan<FaceAnchor> faces,
        float deltaSeconds)
    {
        float dt = Math.Clamp(deltaSeconds, 0.01f, 0.5f);
        _noWindowSec = 0.0f;
        _lastLuminance = vision.FoveatedLuminance;

        if (UpdateMenuCursorActivity(info, dt))
        {
            DecayDynamics(dt);
            return BuildMenuCommand(info);
        }

        UpdateEgoReflexes(vision.Ego, dt);

        if (vision.Ego.IsSceneCut)
        {
            _tracks.Clear();
            _lockedSlot = -1;
            _quietSec = 0.0f;
            _arousal = Math.Min(1.0f, _arousal + 0.30f);
            return BuildIdleCommand(dt, vision.IdleFocusX, vision.IdleFocusY, vision.IdleFocusStrength, sceneCut: true);
        }

        float arousalDelta = _tracks.Update(faces, clusters, ref _lockedSlot, dt);
        _arousal = Math.Min(1.0f, _arousal + arousalDelta);
        return SelectCommand(dt, vision.IdleFocusX, vision.IdleFocusY, vision.IdleFocusStrength, sceneCut: false);
    }

    private bool UpdateMenuCursorActivity(CapturedFrameInfo info, float dt)
    {
        if (!info.IsForeground || !info.CursorVisible)
        {
            _hasLastCursor = false;
            _cursorActiveTimerSec = 0.0f;
            return false;
        }

        if (!_hasLastCursor)
        {
            _hasLastCursor = true;
            _lastCursorX = info.CursorNormX;
            _lastCursorY = info.CursorNormY;
            return false;
        }

        float moved = MathF.Abs(info.CursorNormX - _lastCursorX) + MathF.Abs(info.CursorNormY - _lastCursorY);
        _lastCursorX = info.CursorNormX;
        _lastCursorY = info.CursorNormY;
        if (moved >= CursorMoveThreshold)
        {
            _cursorActiveTimerSec = CursorActiveHoldSec;
        }
        else if (_cursorActiveTimerSec > 0.0f)
        {
            _cursorActiveTimerSec = Math.Max(0.0f, _cursorActiveTimerSec - dt);
        }

        return _cursorActiveTimerSec > 0.0f;
    }

    private AttentionCommand BuildMenuCommand(CapturedFrameInfo info)
    {
        float mx = MapGazeX(info.CursorNormX * 0.62f);
        float my = MapGazeY((info.CursorNormY * 0.52f) - 0.06f);
        return new AttentionCommand(
            mx,
            my,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            Convergence: 0.018f,
            Arousal: 0.12f,
            FoveatedLuminance: _lastLuminance,
            IsTrackingActive: true,
            IsResting: false,
            IsMenuMode: true,
            SceneCutOccurred: false);
    }

    private void UpdateEgoReflexes(EgoMotionEstimate ego, float dt)
    {
        float decay = MathF.Exp(-dt / 0.14f);
        _stabilizationX *= decay;
        _stabilizationY *= decay;
        _turnLeadX *= MathF.Exp(-dt / 0.22f);
        _turnLeadY *= MathF.Exp(-dt / 0.22f);
        _arousal *= MathF.Exp(-dt / 1.4f);

        if (ego.Confidence < 0.25f)
        {
            return;
        }

        float dtScale = Math.Clamp(0.05f / dt, 0.25f, 2.5f);
        float normDx = ego.ShiftX / (FrameGeometry.Width * 0.5f) * dtScale;
        float normDy = ego.ShiftY / (FrameGeometry.Height * 0.5f) * dtScale;
        float speed = MathF.Sqrt((normDx * normDx) + (normDy * normDy));

        if (speed > 0.055f)
        {
            float leadScale = Math.Min(1.0f, (speed - 0.045f) * 5.5f);
            _turnLeadX = Math.Clamp(-normDx * 2.25f * leadScale, -0.42f, 0.42f);
            _turnLeadY = Math.Clamp(normDy * 1.35f * leadScale, -0.22f, 0.22f);
            _stabilizationX = 0.0f;
            _stabilizationY = 0.0f;
        }
        else if (speed > 0.008f && _lockedSlot >= 0)
        {
            _stabilizationX = Math.Clamp(normDx * 0.55f, -0.14f, 0.14f);
            _stabilizationY = Math.Clamp(-normDy * 0.48f, -0.12f, 0.12f);
        }
    }

    private AttentionCommand SelectCommand(float dt, float idleX, float idleY, float idleStrength, bool sceneCut)
    {
        if (_lockedSlot >= 0 && _tracks[_lockedSlot].Active)
        {
            _tracks.AdvanceLockedDwell(_lockedSlot, _preferredDwellSec, dt);
        }
        else
        {
            _lockedSlot = -1;
        }

        int bestSlot = _tracks.PickBestSlot(_lockedSlot, _preferredDwellSec);
        if (bestSlot >= 0)
        {
            _quietSec = 0.0f;
            if (bestSlot != _lockedSlot)
            {
                _lockedSlot = bestSlot;
                ref TrackedTarget picked = ref _tracks[bestSlot];
                picked.DwellSec = 0.0f;
                _preferredDwellSec = picked.IsFace
                    ? NextRange(2.6f, 4.8f)
                    : picked.AreaFraction >= 0.055f
                        ? NextRange(1.4f, 2.4f)
                        : NextRange(0.85f, 1.55f);
            }

            return BuildTrackCommand(_tracks[bestSlot], sceneCut);
        }

        _quietSec += dt;
        return BuildIdleCommand(dt, idleX, idleY, idleStrength, sceneCut);
    }

    private AttentionCommand BuildTrackCommand(TrackedTarget track, bool sceneCut)
    {
        float gx = Math.Clamp(MapGazeX(track.PositionX) + _turnLeadX, -MaxGazeX, MaxGazeX);
        float gy = Math.Clamp(MapGazeY(track.HeadY) + _turnLeadY, -MaxGazeDown, MaxGazeUp);
        float closeness = track.IsFace
            ? Math.Clamp((track.EyeHalfSpanX - 0.06f) / 0.20f, 0.0f, 1.0f)
            : Math.Clamp((track.AreaFraction - 0.07f) / 0.22f, 0.0f, 1.0f);
        float centerFactor = Math.Clamp(1.0f - (MathF.Abs(track.PositionX) * 1.1f), 0.0f, 1.0f);
        float convergence = closeness * centerFactor * 0.036f;

        return new AttentionCommand(
            gx,
            gy,
            Math.Clamp(track.Vx * 0.45f * _sensitivity, -1.0f, 1.0f),
            Math.Clamp(track.Vy * 0.38f * _sensitivity, -0.8f, 0.8f),
            _stabilizationX,
            _stabilizationY,
            convergence,
            _arousal,
            _lastLuminance,
            IsTrackingActive: true,
            IsResting: false,
            IsMenuMode: false,
            SceneCutOccurred: sceneCut,
            IsFaceAnchor: track.IsFace,
            FaceEyeHalfSpanX: track.IsFace ? track.EyeHalfSpanX : 0.0f);
    }

    private AttentionCommand BuildIdleCommand(float dt, float idleX, float idleY, float idleStrength, bool sceneCut)
    {
        if (!_idleLookEnabled)
        {
            return new AttentionCommand(
                Math.Clamp(_turnLeadX, -MaxGazeX, MaxGazeX),
                Math.Clamp(_turnLeadY, -MaxGazeDown, MaxGazeUp),
                0.0f,
                0.0f,
                0.0f,
                0.0f,
                0.0f,
                _arousal,
                _lastLuminance,
                IsTrackingActive: false,
                IsResting: false,
                IsMenuMode: false,
                SceneCutOccurred: sceneCut);
        }

        _idleTimerSec -= dt;
        if (_quietSec >= IdleStartDelaySec && _idleTimerSec <= 0.0f)
        {
            _idleTimerSec = NextRange(3.2f, 6.2f);
            float roll = NextUnit();
            (_idleTargetX, _idleTargetY) = roll < 0.56f
                ? (NextRange(-0.08f, 0.08f), NextRange(-0.03f, 0.06f))
                : idleStrength > 0.26f && roll < 0.84f
                    ? (MapGazeX(idleX * 0.62f), MapGazeY(idleY * 0.55f))
                    : (NextRange(-0.22f, 0.22f), NextRange(-0.08f, 0.12f));
        }

        return new AttentionCommand(
            Math.Clamp(_idleTargetX + _turnLeadX, -MaxGazeX, MaxGazeX),
            Math.Clamp(_idleTargetY + _turnLeadY, -MaxGazeDown, MaxGazeUp),
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            _arousal,
            _lastLuminance,
            IsTrackingActive: false,
            IsResting: false,
            IsMenuMode: false,
            SceneCutOccurred: sceneCut);
    }

    private void DecayDynamics(float dt)
    {
        float decay = MathF.Exp(-dt / 0.18f);
        _stabilizationX *= decay;
        _stabilizationY *= decay;
        _turnLeadX *= decay;
        _turnLeadY *= decay;
        _arousal *= MathF.Exp(-dt / 1.4f);
    }

    private float MapGazeX(float screenX) =>
        MaxGazeX * MathF.Tanh(screenX * 0.78f * _sensitivity);

    private float MapGazeY(float screenY) =>
        screenY >= 0.0f
            ? MaxGazeUp * MathF.Tanh(screenY * 0.75f * _sensitivity)
            : MaxGazeDown * MathF.Tanh(screenY * 0.78f * _sensitivity);

    private float NextUnit()
    {
        uint randomBits = _rngState;
        randomBits ^= randomBits << 13;
        randomBits ^= randomBits >> 17;
        randomBits ^= randomBits << 5;
        _rngState = randomBits;
        return (randomBits & 0x00FFFFFFu) / 16777216.0f;
    }

    private float NextRange(float min, float max) => min + ((max - min) * NextUnit());
}
