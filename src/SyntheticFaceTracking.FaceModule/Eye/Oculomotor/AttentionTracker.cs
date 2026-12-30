using SyntheticFaceTracking.FaceModule.Eye.Capture;
using SyntheticFaceTracking.FaceModule.Eye.Vision;

namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

internal sealed class AttentionTracker
{
    private const float NoWindowRestDelaySec = 1.2f;
    private const float IdleStartDelaySec = 2.4f;
    private const float DefaultRestY = -0.04f;

    private const float MaxGazeX = 0.72f;
    private const float MaxGazeUp = 0.54f;
    private const float MaxGazeDown = 0.60f;
    private const float TanHalfFovX = 0.92f;
    private const float TanHalfFovY = 0.56f;
    private const float EyeSpanRadX = 0.52f;
    private const float EyeSpanRadUp = 0.44f;
    private const float EyeSpanRadDown = 0.46f;
    private const float HandSuppressRadius = 0.24f;
    private const float PeripheralGazeThreshold = 0.48f;

    private readonly TargetTrackTable _tracks = new();
    private readonly SalientCluster[] _filteredClusters = new SalientCluster[MotionSaliencyAnalyzer.MaxClusters];
    private readonly FaceAnchor[] _filteredFaces = new FaceAnchor[EyeFaceDetector.MaxFaces];
    private readonly float _sensitivity;
    private readonly bool _idleLookEnabled;

    private uint _rngState;
    private int _lockedSlot = -1;
    private float _preferredDwellSec = 3.0f;
    private float _quietSec;
    private float _noWindowSec;
    private float _idleTimerSec;
    private float _idleTargetX;
    private float _idleTargetY = DefaultRestY;
    private float _lastLuminance = 0.45f;
    private float _stabilizationX;
    private float _stabilizationY;
    private float _turnLeadX;
    private float _turnLeadY;
    private float _arousal;
    private bool _fastHeadTurn;

    public AttentionTracker(float sensitivity = 1.0f, bool idleLookEnabled = true, uint seed = 0x5EEDFACE)
    {
        _sensitivity = ClampFinite(sensitivity, 0.25f, 2.0f, 1.0f);
        _idleLookEnabled = idleLookEnabled;
        _rngState = seed == 0 ? 1u : seed;
        _idleTimerSec = NextRange(3.2f, 5.6f);
    }

    public void Reset()
    {
        _tracks.Clear();
        _lockedSlot = -1;
        _preferredDwellSec = 3.0f;
        _quietSec = 0.0f;
        _noWindowSec = 0.0f;
        _idleTimerSec = NextRange(3.2f, 5.6f);
        _lastLuminance = 0.45f;
        _stabilizationX = 0.0f;
        _stabilizationY = 0.0f;
        _turnLeadX = 0.0f;
        _turnLeadY = 0.0f;
        _arousal = 0.0f;
        _fastHeadTurn = false;
        _idleTargetX = 0.0f;
        _idleTargetY = DefaultRestY;
    }

    public AttentionCommand OnNoWindow(float deltaSeconds)
    {
        float dt = ClampFinite(deltaSeconds, 0.005f, 0.5f, 0.033f);
        _noWindowSec += dt;
        DecayDynamics(dt);
        if (_noWindowSec >= NoWindowRestDelaySec)
        {
            _lockedSlot = -1;
            _tracks.Clear();
            return AttentionCommand.Resting;
        }

        return BuildIdleCommand(dt, 0.0f, DefaultRestY, 0.0f, sceneCut: false, inVr: false);
    }

    public AttentionCommand OnUnchanged(CapturedFrameInfo info, float deltaSeconds)
    {
        _ = info;
        float dt = ClampFinite(deltaSeconds, 0.005f, 0.5f, 0.033f);
        _noWindowSec = 0.0f;
        DecayDynamics(dt);
        _tracks.AgeWithoutDetections(ref _lockedSlot, dt);
        return SelectCommand(dt, 0.0f, DefaultRestY, 0.0f, sceneCut: false, inVr: false);
    }

    public AttentionCommand Update(
        CapturedFrameInfo info,
        VisionFrameResult vision,
        ReadOnlySpan<SalientCluster> clusters,
        float deltaSeconds) =>
        Update(info, vision, clusters, [], OpenVrPose.None, deltaSeconds);

    public AttentionCommand Update(
        CapturedFrameInfo info,
        VisionFrameResult vision,
        ReadOnlySpan<SalientCluster> clusters,
        ReadOnlySpan<FaceAnchor> faces,
        float deltaSeconds) =>
        Update(info, vision, clusters, faces, OpenVrPose.None, deltaSeconds);

    public AttentionCommand Update(
        CapturedFrameInfo info,
        VisionFrameResult vision,
        ReadOnlySpan<SalientCluster> clusters,
        ReadOnlySpan<FaceAnchor> faces,
        OpenVrPose vrPose,
        float deltaSeconds)
    {
        _ = info;
        float dt = ClampFinite(deltaSeconds, 0.01f, 0.5f, 0.033f);
        _noWindowSec = 0.0f;
        _lastLuminance = ClampFinite(vision.FoveatedLuminance, 0.0f, 1.0f, 0.45f);
        float idleX = ClampFinite(vision.IdleFocusX, -1.0f, 1.0f, 0.0f);
        float idleY = ClampFinite(vision.IdleFocusY, -1.0f, 1.0f, DefaultRestY);
        float idleStrength = ClampFinite(vision.IdleFocusStrength, 0.0f, 1.0f, 0.0f);

        UpdateEgoReflexes(vision.Ego, vrPose, dt);

        if (vision.Ego.IsSceneCut)
        {
            _tracks.Clear();
            _lockedSlot = -1;
            _quietSec = 0.0f;
            _arousal = Math.Min(1.0f, _arousal + 0.25f);
            return BuildIdleCommand(dt, idleX, idleY, idleStrength, sceneCut: true, vrPose.HasHmd);
        }

        int keptFaces = FilterFiniteFaces(faces, _filteredFaces);
        int keptClusters = FilterClusters(clusters, vrPose, _filteredClusters);
        float arousalDelta = _tracks.Update(
            _filteredFaces.AsSpan(0, keptFaces),
            _filteredClusters.AsSpan(0, keptClusters),
            vision.Ego,
            ref _lockedSlot,
            dt);
        _arousal = Math.Min(1.0f, _arousal + ClampFinite(arousalDelta, 0.0f, 1.0f, 0.0f));
        return SelectCommand(dt, idleX, idleY, idleStrength, sceneCut: false, vrPose.HasHmd);
    }

    private static int FilterFiniteFaces(ReadOnlySpan<FaceAnchor> faces, Span<FaceAnchor> destination)
    {
        int count = 0;
        int limit = Math.Min(faces.Length, destination.Length);
        for (int index = 0; index < limit; index++)
        {
            FaceAnchor face = faces[index];
            if (!float.IsFinite(face.CenterX)
                || !float.IsFinite(face.CenterY)
                || !float.IsFinite(face.EyeHalfSpanX)
                || !float.IsFinite(face.Confidence))
            {
                continue;
            }

            destination[count++] = new FaceAnchor(
                Math.Clamp(face.CenterX, -1.0f, 1.0f),
                Math.Clamp(face.CenterY, -1.0f, 1.0f),
                Math.Clamp(face.EyeHalfSpanX, 0.0f, 1.0f),
                Math.Clamp(face.Confidence, 0.0f, 1.0f),
                face.IsBrightEyes);
        }

        return count;
    }

    private static int FilterClusters(
        ReadOnlySpan<SalientCluster> clusters,
        OpenVrPose vrPose,
        Span<SalientCluster> destination)
    {
        bool checkHands = vrPose.HasHmd && (vrPose.LeftHandValid || vrPose.RightHandValid);
        int count = 0;
        int limit = Math.Min(clusters.Length, destination.Length);
        for (int index = 0; index < limit; index++)
        {
            SalientCluster cluster = clusters[index];
            if (!float.IsFinite(cluster.CenterX)
                || !float.IsFinite(cluster.CenterY)
                || !float.IsFinite(cluster.HeadBiasY)
                || !float.IsFinite(cluster.Energy)
                || !float.IsFinite(cluster.Novelty)
                || !float.IsFinite(cluster.AreaFraction)
                || !float.IsFinite(cluster.BoundingWidth)
                || !float.IsFinite(cluster.BoundingHeight))
            {
                continue;
            }

            if (checkHands
                && (MatchesGesturingHand(cluster, vrPose.LeftHandValid, vrPose.LeftHandNormX, vrPose.LeftHandNormY, vrPose.LeftHandDepthM)
                    || MatchesGesturingHand(cluster, vrPose.RightHandValid, vrPose.RightHandNormX, vrPose.RightHandNormY, vrPose.RightHandDepthM)))
            {
                continue;
            }

            destination[count++] = new SalientCluster(
                Math.Clamp(cluster.CenterX, -1.0f, 1.0f),
                Math.Clamp(cluster.CenterY, -1.0f, 1.0f),
                Math.Clamp(cluster.HeadBiasY, -1.0f, 1.0f),
                Math.Clamp(cluster.Energy, 0.0f, 1000.0f),
                Math.Clamp(cluster.Novelty, 0.0f, 100.0f),
                Math.Clamp(cluster.AreaFraction, 0.0f, 1.0f),
                Math.Clamp(cluster.BoundingWidth, 0.0f, 1.0f),
                Math.Clamp(cluster.BoundingHeight, 0.0f, 1.0f));
        }

        return count;
    }

    private static bool MatchesGesturingHand(
        SalientCluster cluster,
        bool valid,
        float handX,
        float handY,
        float handDepthM)
    {
        if (!valid
            || !float.IsFinite(handX)
            || !float.IsFinite(handY)
            || !float.IsFinite(handDepthM)
            || handY > 0.25f
            || handDepthM < 0.26f)
        {
            return false;
        }

        float dx = cluster.CenterX - handX;
        float dy = cluster.CenterY - handY;
        return ((dx * dx) + (dy * dy)) <= HandSuppressRadius * HandSuppressRadius;
    }

    private void UpdateEgoReflexes(EgoMotionEstimate ego, OpenVrPose vrPose, float dt)
    {
        _turnLeadX *= MathF.Exp(-dt / 0.20f);
        _turnLeadY *= MathF.Exp(-dt / 0.20f);
        _arousal *= MathF.Exp(-dt / 1.4f);
        _fastHeadTurn = false;

        if (vrPose.HasHmd)
        {
            UpdateOpenVrReflexes(vrPose, dt);
            return;
        }

        UpdateVisualEgoReflexes(ego, dt);
    }

    private void UpdateOpenVrReflexes(OpenVrPose vrPose, float dt)
    {
        float reflexDecay = MathF.Exp(-dt / 0.22f);
        _stabilizationX *= reflexDecay;
        _stabilizationY *= reflexDecay;

        float yawRate = ClampFinite(vrPose.HeadYawRadPerSec, -12.0f, 12.0f, 0.0f);
        float pitchRate = ClampFinite(vrPose.HeadPitchRadPerSec, -10.0f, 10.0f, 0.0f);
        float omega = MathF.Sqrt((yawRate * yawRate) + (pitchRate * pitchRate));
        if (omega > 1.25f)
        {
            float leadScale = Math.Min(1.0f, (omega - 1.0f) * 0.55f);
            _turnLeadX = Math.Clamp(yawRate * 0.15f * leadScale, -0.34f, 0.34f);
            _turnLeadY = Math.Clamp(pitchRate * 0.10f * leadScale, -0.18f, 0.18f);
            _stabilizationX = 0.0f;
            _stabilizationY = 0.0f;
            _fastHeadTurn = omega > 1.55f;
        }
        else if (omega > 0.06f && _lockedSlot >= 0)
        {
            float deltaYawGaze = -yawRate * dt * 0.72f;
            float deltaPitchGaze = -pitchRate * dt * 0.65f;
            float velYawGaze = -yawRate * 0.055f;
            float velPitchGaze = -pitchRate * 0.048f;
            _stabilizationX = Math.Clamp(_stabilizationX + deltaYawGaze + (velYawGaze * 0.35f), -0.18f, 0.18f);
            _stabilizationY = Math.Clamp(_stabilizationY + deltaPitchGaze + (velPitchGaze * 0.35f), -0.14f, 0.14f);
        }
    }

    private void UpdateVisualEgoReflexes(EgoMotionEstimate ego, float dt)
    {
        float decay = MathF.Exp(-dt / 0.16f);
        _stabilizationX *= decay;
        _stabilizationY *= decay;

        if (!float.IsFinite(ego.Confidence) || ego.Confidence < 0.25f || !float.IsFinite(ego.ShiftX) || !float.IsFinite(ego.ShiftY))
        {
            return;
        }

        float dtScale = Math.Clamp(0.05f / dt, 0.25f, 2.5f);
        float normDx = ego.ShiftX / (FrameGeometry.Width * 0.5f) * dtScale;
        float normDy = ego.ShiftY / (FrameGeometry.Height * 0.5f) * dtScale;
        float speed = MathF.Sqrt((normDx * normDx) + (normDy * normDy));

        if (speed > 0.065f)
        {
            float leadScale = Math.Min(1.0f, (speed - 0.055f) * 6.0f);
            _turnLeadX = Math.Clamp(-normDx * 2.25f * leadScale, -0.38f, 0.38f);
            _turnLeadY = Math.Clamp(normDy * 1.30f * leadScale, -0.20f, 0.20f);
            _stabilizationX = 0.0f;
            _stabilizationY = 0.0f;
            _fastHeadTurn = speed > 0.105f;
        }
        else if (speed > 0.008f && _lockedSlot >= 0)
        {
            _stabilizationX = Math.Clamp(normDx * 0.55f, -0.14f, 0.14f);
            _stabilizationY = Math.Clamp(-normDy * 0.48f, -0.12f, 0.12f);
        }
    }

    private AttentionCommand SelectCommand(float dt, float idleX, float idleY, float idleStrength, bool sceneCut, bool inVr)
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
            ref TrackedTarget candidate = ref _tracks[bestSlot];
            if (!candidate.IsFace && candidate.MissedSec > 0.0f && MathF.Abs(_turnLeadX) >= 0.12f)
            {
                _lockedSlot = -1;
                _quietSec += dt;
                return BuildIdleCommand(dt, idleX, idleY, idleStrength, sceneCut, inVr);
            }

            _quietSec = 0.0f;
            if (bestSlot != _lockedSlot)
            {
                _lockedSlot = bestSlot;
                candidate.DwellSec = 0.0f;
                _preferredDwellSec = ChoosePreferredDwell(candidate);
            }

            return BuildTrackCommand(candidate, sceneCut);
        }

        _quietSec += dt;
        return BuildIdleCommand(dt, idleX, idleY, idleStrength, sceneCut, inVr);
    }

    private float ChoosePreferredDwell(in TrackedTarget candidate)
    {
        float mappedAbsX = MathF.Abs(MapGazeX(candidate.PositionX));
        bool peripheral = mappedAbsX > PeripheralGazeThreshold;
        return candidate.IsFace
            ? peripheral ? NextRange(1.2f, 2.1f) : NextRange(3.0f, 5.4f)
            : peripheral
                ? NextRange(0.70f, 1.25f)
                : candidate.AreaFraction >= 0.055f
                    ? NextRange(1.35f, 2.25f)
                    : NextRange(0.80f, 1.45f);
    }

    private AttentionCommand BuildTrackCommand(TrackedTarget track, bool sceneCut)
    {
        float mappedX = MapGazeX(track.PositionX);
        float mappedY = MapGazeY(track.HeadY);
        float leadX = track.IsFace && (_turnLeadX * mappedX > 0.0f) ? _turnLeadX * 0.20f : _turnLeadX;
        float leadY = track.IsFace && (_turnLeadY * mappedY > 0.0f) ? _turnLeadY * 0.20f : _turnLeadY;
        float gx = Math.Clamp(mappedX + leadX, -MaxGazeX, MaxGazeX);
        float gy = Math.Clamp(mappedY + leadY, -MaxGazeDown, MaxGazeUp);
        float closeness = track.IsFace
            ? Math.Clamp((track.EyeHalfSpanX - 0.06f) / 0.20f, 0.0f, 1.0f)
            : Math.Clamp((track.AreaFraction - 0.07f) / 0.22f, 0.0f, 1.0f);
        float centerFactor = Math.Clamp(1.0f - (MathF.Abs(track.PositionX) * 1.1f), 0.0f, 1.0f);
        float convergence = closeness * centerFactor * 0.036f;

        return new AttentionCommand(
            gx,
            gy,
            Math.Clamp(track.Vx * 0.42f * _sensitivity, -1.0f, 1.0f),
            Math.Clamp(track.Vy * 0.35f * _sensitivity, -0.8f, 0.8f),
            _stabilizationX,
            _stabilizationY,
            convergence,
            _arousal,
            _lastLuminance,
            IsTrackingActive: true,
            IsResting: false,
            SceneCutOccurred: sceneCut,
            IsFaceAnchor: track.IsFace,
            FaceEyeHalfSpanX: track.IsFace ? track.EyeHalfSpanX : 0.0f,
            FastHeadTurn: _fastHeadTurn);
    }

    private AttentionCommand BuildIdleCommand(float dt, float idleX, float idleY, float idleStrength, bool sceneCut, bool inVr)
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
                SceneCutOccurred: sceneCut,
                FastHeadTurn: _fastHeadTurn);
        }

        _idleTimerSec -= dt;
        if (_quietSec >= IdleStartDelaySec && _idleTimerSec <= 0.0f)
        {
            _idleTimerSec = NextRange(3.4f, 6.4f);
            float roll = NextUnit();
            (_idleTargetX, _idleTargetY) = roll < 0.72f
                ? (NextRange(-0.055f, 0.055f), NextRange(-0.075f, 0.01f))
                : !inVr && idleStrength > 0.55f && roll < 0.86f
                    ? (MapGazeX(idleX * 0.36f), MapGazeY(idleY * 0.32f))
                    : (NextRange(-0.13f, 0.13f), NextRange(-0.095f, 0.025f));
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
            SceneCutOccurred: sceneCut,
            FastHeadTurn: _fastHeadTurn);
    }

    private void DecayDynamics(float dt)
    {
        float decay = MathF.Exp(-dt / 0.18f);
        _stabilizationX *= decay;
        _stabilizationY *= decay;
        _turnLeadX *= decay;
        _turnLeadY *= decay;
        _arousal *= MathF.Exp(-dt / 1.4f);
        _fastHeadTurn = false;
    }

    private float MapGazeX(float screenX) =>
        MaxGazeX * MathF.Tanh(MathF.Atan(screenX * TanHalfFovX) / EyeSpanRadX * _sensitivity);

    private float MapGazeY(float screenY)
    {
        float angle = MathF.Atan(screenY * TanHalfFovY);
        return screenY >= 0.0f
            ? MaxGazeUp * MathF.Tanh(angle / EyeSpanRadUp * _sensitivity)
            : MaxGazeDown * MathF.Tanh(angle / EyeSpanRadDown * _sensitivity);
    }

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

    private static float ClampFinite(float value, float min, float max, float fallback) =>
        float.IsFinite(value) ? Math.Clamp(value, min, max) : fallback;
}
