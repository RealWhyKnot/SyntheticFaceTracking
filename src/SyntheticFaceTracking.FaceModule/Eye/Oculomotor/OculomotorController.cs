namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

internal sealed class OculomotorController
{
    private const float MaxGazeX = 0.72f;
    private const float MaxGazeUp = 0.54f;
    private const float MaxGazeDown = 0.60f;
    private const float SaccadeTriggerDist = 0.055f;
    private const float SaccadeRefractorySec = 0.145f;
    private const float GazeBlinkThreshold = 0.30f;
    private const float BlinkCloseSec = 0.068f;
    private const float BlinkHoldSec = 0.024f;
    private const float BlinkOpenSec = 0.120f;
    private const float SettledTolerance = 0.002f;

    private readonly EyeExpressionBlender _expressions;
    private uint _rngState;

    private float _saccadeStartX;
    private float _saccadeStartY;
    private float _saccadeEndX;
    private float _saccadeEndY;
    private float _saccadeElapsed;
    private float _saccadeDuration;
    private float _saccadeOvershoot;
    private bool _inSaccade;
    private float _saccadeCooldownSec;

    private float _microX;
    private float _microY;
    private float _microTimerSec;
    private float _ouFastX;
    private float _ouFastY;
    private float _ouSlowX;
    private float _ouSlowY;
    private float _browDrift;

    private float _triangleX;
    private float _triangleY;
    private float _triangleTimerSec = 0.65f;
    private int _triangleSpot = -1;

    private float _speakingStreakSec;
    private float _nextAversionAtSec = 2.0f;
    private float _aversionRemainSec;
    private float _aversionTargetX;
    private float _aversionTargetY;
    private float _lastAversionSide = 1.0f;
    private bool _aversionActive;

    private float _blinkTimerSec;
    private float _blinkElapsed;
    private float _blinkDepth = 1.0f;
    private float _sinceLastBlinkSec = 3.0f;
    private bool _inBlink;
    private bool _pendingDoubleBlink;
    private bool _wasSpeaking;
    private bool _wasFastHeadTurn;

    public OculomotorController(uint seed = 0x1337C0DE, float expressionStrength = 1.0f)
    {
        _rngState = seed == 0 ? 1u : seed;
        _expressions = new EyeExpressionBlender(expressionStrength);
        _blinkTimerSec = NextRange(2.8f, 5.4f);
        _microTimerSec = NextRange(0.9f, 2.2f);
        _nextAversionAtSec = NextRange(2.2f, 3.6f);
    }

    public bool IsSettled { get; private set; } = true;

    public bool IsInFastMotion => _inSaccade || _inBlink;

    public float CurrentGazeX { get; private set; }

    public float CurrentGazeY { get; private set; }

    public void Reset()
    {
        CurrentGazeX = 0.0f;
        CurrentGazeY = 0.0f;
        ResetSaccadeAndBlink();
        ResetDriftAndSocial();
        _expressions.Reset();
        IsSettled = true;
    }

    public EyePose Step(AttentionCommand command, VoiceContext voice, float deltaSeconds)
    {
        float dt = ClampFinite(deltaSeconds, 0.001f, 0.1f, 0.016f);
        if (command.IsResting)
        {
            return StepResting(dt);
        }

        IsSettled = false;
        StepSpeechAversion(command, voice, dt);
        StepFaceTriangle(command, dt);
        float offsetX = _aversionActive ? _aversionTargetX : _triangleX;
        float offsetY = _aversionActive ? _aversionTargetY : _triangleY;
        float targetX = ClampFinite(command.TargetX, -MaxGazeX, MaxGazeX, 0.0f);
        float targetY = ClampFinite(command.TargetY, -MaxGazeDown, MaxGazeUp, 0.0f);
        float stabX = ClampFinite(command.StabilizationX, -0.4f, 0.4f, 0.0f);
        float stabY = ClampFinite(command.StabilizationY, -0.4f, 0.4f, 0.0f);
        float desiredX = Math.Clamp(targetX + stabX + offsetX, -MaxGazeX, MaxGazeX);
        float desiredY = Math.Clamp(targetY + stabY + offsetY, -MaxGazeDown, MaxGazeUp);

        StepGaze(desiredX, desiredY, command, dt);
        float blinkAmount = StepBlink(command, voice, dt);
        _expressions.Step(command, voice, CurrentGazeY, blinkAmount, _aversionActive, dt);

        return ComposePose(blinkAmount);
    }

    private void ResetSaccadeAndBlink()
    {
        _saccadeStartX = 0.0f;
        _saccadeStartY = 0.0f;
        _saccadeEndX = 0.0f;
        _saccadeEndY = 0.0f;
        _saccadeElapsed = 0.0f;
        _saccadeDuration = 0.0f;
        _saccadeOvershoot = 0.0f;
        _inSaccade = false;
        _saccadeCooldownSec = 0.0f;
        _blinkTimerSec = NextRange(2.8f, 5.4f);
        _blinkElapsed = 0.0f;
        _blinkDepth = 1.0f;
        _sinceLastBlinkSec = 3.0f;
        _inBlink = false;
        _pendingDoubleBlink = false;
        _wasSpeaking = false;
        _wasFastHeadTurn = false;
    }

    private void ResetDriftAndSocial()
    {
        _microX = 0.0f;
        _microY = 0.0f;
        _microTimerSec = NextRange(0.9f, 2.2f);
        _ouFastX = 0.0f;
        _ouFastY = 0.0f;
        _ouSlowX = 0.0f;
        _ouSlowY = 0.0f;
        _browDrift = 0.0f;
        _triangleX = 0.0f;
        _triangleY = 0.0f;
        _triangleTimerSec = 0.65f;
        _triangleSpot = -1;
        _speakingStreakSec = 0.0f;
        _nextAversionAtSec = NextRange(2.2f, 3.6f);
        _aversionActive = false;
        _aversionRemainSec = 0.0f;
        _aversionTargetX = 0.0f;
        _aversionTargetY = 0.0f;
        _lastAversionSide = 1.0f;
    }

    private EyePose StepResting(float dt)
    {
        _inSaccade = false;
        _saccadeCooldownSec = 0.0f;
        _inBlink = false;
        _pendingDoubleBlink = false;
        _wasFastHeadTurn = false;
        _aversionActive = false;
        _aversionRemainSec = 0.0f;
        _speakingStreakSec = 0.0f;
        _triangleX = 0.0f;
        _triangleY = 0.0f;
        _triangleSpot = -1;

        float step = 1.0f - MathF.Exp(-dt / 0.16f);
        CurrentGazeX = MoveTowardZero(CurrentGazeX, step);
        CurrentGazeY = MoveTowardZero(CurrentGazeY, step);
        _microX = MoveTowardZero(_microX, step);
        _microY = MoveTowardZero(_microY, step);
        _ouFastX = MoveTowardZero(_ouFastX, step);
        _ouFastY = MoveTowardZero(_ouFastY, step);
        _ouSlowX = MoveTowardZero(_ouSlowX, step);
        _ouSlowY = MoveTowardZero(_ouSlowY, step);
        _browDrift = MoveTowardZero(_browDrift, step);
        _expressions.StepResting(step);

        IsSettled = CurrentGazeX == 0.0f
            && CurrentGazeY == 0.0f
            && _microX == 0.0f
            && _microY == 0.0f
            && _ouFastX == 0.0f
            && _ouFastY == 0.0f
            && _ouSlowX == 0.0f
            && _ouSlowY == 0.0f
            && _browDrift == 0.0f
            && _expressions.IsRestingSettled;
        return ComposePose(blinkAmount: 0.0f);
    }

    private void StepGaze(float desiredX, float desiredY, AttentionCommand command, float dt)
    {
        if (_saccadeCooldownSec > 0.0f)
        {
            _saccadeCooldownSec = Math.Max(0.0f, _saccadeCooldownSec - dt);
        }

        float errorX = desiredX - CurrentGazeX;
        float errorY = desiredY - CurrentGazeY;
        float distance = MathF.Sqrt((errorX * errorX) + (errorY * errorY));

        if (_inSaccade)
        {
            AdvanceSaccade(dt);
        }
        else if (distance >= SaccadeTriggerDist && _saccadeCooldownSec <= 0.0f)
        {
            BeginSaccade(desiredX, desiredY, distance);
            AdvanceSaccade(dt);
        }
        else
        {
            float pursuitRate = command.IsTrackingActive ? 7.5f : 4.2f;
            float alpha = 1.0f - MathF.Exp(-pursuitRate * dt);
            float velX = ClampFinite(command.VelocityX, -2.0f, 2.0f, 0.0f);
            float velY = ClampFinite(command.VelocityY, -2.0f, 2.0f, 0.0f);
            CurrentGazeX = Math.Clamp(CurrentGazeX + (errorX * alpha) + (velX * dt * 0.25f), -MaxGazeX, MaxGazeX);
            CurrentGazeY = Math.Clamp(CurrentGazeY + (errorY * alpha) + (velY * dt * 0.20f), -MaxGazeDown, MaxGazeUp);
        }

        StepMicroMotion(dt);
    }

    private void StepFaceTriangle(AttentionCommand command, float dt)
    {
        if (!command.IsFaceAnchor || _aversionActive)
        {
            _triangleX = 0.0f;
            _triangleY = 0.0f;
            _triangleSpot = -1;
            return;
        }

        _triangleTimerSec -= dt;
        if (_triangleTimerSec > 0.0f && _triangleSpot >= 0)
        {
            return;
        }

        float span = ClampFinite(command.FaceEyeHalfSpanX * 0.36f, 0.025f, 0.068f, 0.04f);
        float roll = NextUnit();
        int nextSpot = _triangleSpot switch
        {
            0 => roll < 0.78f ? 1 : 2,
            1 => roll < 0.78f ? 0 : 2,
            _ => roll < 0.50f ? 0 : 1,
        };
        _triangleTimerSec = nextSpot == 2 ? NextRange(0.45f, 0.90f) : NextRange(0.85f, 1.95f);
        _triangleSpot = nextSpot;

        (_triangleX, _triangleY) = nextSpot switch
        {
            0 => (-span, 0.0f),
            1 => (span, 0.0f),
            _ => (0.0f, -span * 1.12f),
        };
    }

    private void StepSpeechAversion(AttentionCommand command, VoiceContext voice, float dt)
    {
        if (command.IsResting || !command.IsFaceAnchor)
        {
            _aversionActive = false;
            _aversionRemainSec = 0.0f;
            _speakingStreakSec = 0.0f;
            return;
        }

        bool speakingNow = ClampFinite(voice.SpeechEnergy, 0.0f, 1.0f, 0.0f) > 0.28f;
        if (!speakingNow)
        {
            _aversionActive = false;
            _aversionRemainSec = 0.0f;
            _speakingStreakSec = Math.Max(0.0f, _speakingStreakSec - (dt * 1.5f));
            return;
        }

        _speakingStreakSec += dt;
        if (_aversionActive)
        {
            _aversionRemainSec -= dt;
            if (_aversionRemainSec <= 0.0f)
            {
                _aversionActive = false;
                _speakingStreakSec = 0.0f;
                _nextAversionAtSec = NextRange(3.6f, 6.5f);
            }

            return;
        }

        if (_speakingStreakSec >= _nextAversionAtSec)
        {
            _aversionActive = true;
            _aversionRemainSec = NextRange(0.40f, 0.85f);
            _lastAversionSide = NextUnit() < 0.72f ? -_lastAversionSide : _lastAversionSide;
            _aversionTargetX = _lastAversionSide * NextRange(0.14f, 0.21f);
            _aversionTargetY = NextRange(-0.04f, 0.03f);
            if (!_inBlink && _sinceLastBlinkSec >= 1.1f && NextUnit() < 0.30f)
            {
                StartBlink(allowDouble: false);
            }
        }
    }

    private void BeginSaccade(float targetX, float targetY, float distance)
    {
        _saccadeStartX = CurrentGazeX;
        _saccadeStartY = CurrentGazeY;
        _saccadeEndX = targetX;
        _saccadeEndY = targetY;
        _saccadeElapsed = 0.0f;
        _saccadeDuration = Math.Clamp(0.030f + (0.068f * distance), 0.032f, 0.095f);
        _saccadeOvershoot = distance > 0.24f ? 0.038f : 0.0f;
        _inSaccade = true;

        if (!_inBlink
            && distance >= GazeBlinkThreshold
            && _sinceLastBlinkSec >= 0.85f
            && NextUnit() < 0.48f)
        {
            StartBlink(allowDouble: false);
        }
    }

    private void AdvanceSaccade(float dt)
    {
        _saccadeElapsed += dt;
        float progress = Math.Clamp(_saccadeElapsed / _saccadeDuration, 0.0f, 1.0f);
        float warped = 1.0f - MathF.Pow(1.0f - progress, 1.38f);
        float smooth = warped * warped * (3.0f - (2.0f * warped));
        float overshoot = _saccadeOvershoot * MathF.Sin(progress * MathF.PI) * progress;
        float blend = smooth + overshoot;

        CurrentGazeX = Math.Clamp(_saccadeStartX + ((_saccadeEndX - _saccadeStartX) * blend), -MaxGazeX, MaxGazeX);
        CurrentGazeY = Math.Clamp(_saccadeStartY + ((_saccadeEndY - _saccadeStartY) * blend), -MaxGazeDown, MaxGazeUp);

        if (progress >= 1.0f)
        {
            CurrentGazeX = _saccadeEndX;
            CurrentGazeY = _saccadeEndY;
            _inSaccade = false;
            _saccadeCooldownSec = SaccadeRefractorySec;
        }
    }

    private void StepMicroMotion(float dt)
    {
        float sqrtDt = MathF.Sqrt(dt);
        float fastDecay = MathF.Exp(-dt / 0.55f);
        float slowDecay = MathF.Exp(-dt / 2.80f);
        _ouFastX = Math.Clamp((_ouFastX * fastDecay) + (NextSigned() * 0.0042f * sqrtDt), -0.008f, 0.008f);
        _ouFastY = Math.Clamp((_ouFastY * fastDecay) + (NextSigned() * 0.0032f * sqrtDt), -0.006f, 0.006f);
        _ouSlowX = Math.Clamp((_ouSlowX * slowDecay) + (NextSigned() * 0.0024f * sqrtDt), -0.007f, 0.007f);
        _ouSlowY = Math.Clamp((_ouSlowY * slowDecay) + (NextSigned() * 0.0018f * sqrtDt), -0.005f, 0.005f);
        _browDrift = Math.Clamp((_browDrift * slowDecay) + (NextSigned() * 0.025f * sqrtDt), -0.045f, 0.045f);

        _microTimerSec -= dt;
        if (!_inSaccade && !_inBlink && _microTimerSec <= 0.0f)
        {
            _microTimerSec = NextRange(1.0f, 2.6f);
            float angle = NextRange(0.0f, MathF.PI * 2.0f);
            float amp = NextRange(0.008f, 0.020f);
            _microX = MathF.Cos(angle) * amp;
            _microY = MathF.Sin(angle) * amp * 0.7f;
        }
        else
        {
            float decay = MathF.Exp(-dt / 0.55f);
            _microX *= decay;
            _microY *= decay;
        }
    }

    private float StepBlink(AttentionCommand command, VoiceContext voice, float dt)
    {
        _sinceLastBlinkSec += dt;

        bool speakingNow = ClampFinite(voice.SpeechEnergy, 0.0f, 1.0f, 0.0f) > 0.22f;
        if (_wasSpeaking && !speakingNow && !_inBlink && _sinceLastBlinkSec >= 1.8f && NextUnit() < 0.45f)
        {
            _blinkTimerSec = Math.Min(_blinkTimerSec, NextRange(0.05f, 0.24f));
        }

        _wasSpeaking = speakingNow;

        bool headTurnRising = command.FastHeadTurn && !_wasFastHeadTurn;
        _wasFastHeadTurn = command.FastHeadTurn;
        if (headTurnRising && !_inBlink && _sinceLastBlinkSec >= 0.80f && NextUnit() < 0.38f)
        {
            StartBlink(allowDouble: false);
        }

        if (command.SceneCutOccurred && !_inBlink && _sinceLastBlinkSec >= 0.75f && NextUnit() < 0.55f)
        {
            StartBlink(allowDouble: false);
        }

        return AdvanceBlinkEnvelope(dt);
    }

    private float AdvanceBlinkEnvelope(float dt)
    {
        if (!_inBlink)
        {
            _blinkTimerSec -= dt;
            if (_blinkTimerSec <= 0.0f)
            {
                StartBlink(allowDouble: true);
            }

            return 0.0f;
        }

        _blinkElapsed += dt;
        float total = BlinkCloseSec + BlinkHoldSec + BlinkOpenSec;
        if (_blinkElapsed >= total)
        {
            _inBlink = false;
            _sinceLastBlinkSec = 0.0f;
            _blinkTimerSec = _pendingDoubleBlink ? NextRange(0.14f, 0.22f) : NextRange(2.8f, 6.2f);
            _pendingDoubleBlink = false;
            return 0.0f;
        }

        if (_blinkElapsed < BlinkCloseSec)
        {
            float progress = _blinkElapsed / BlinkCloseSec;
            return _blinkDepth * progress * progress * (3.0f - (2.0f * progress));
        }

        if (_blinkElapsed < BlinkCloseSec + BlinkHoldSec)
        {
            return _blinkDepth;
        }

        float openT = (_blinkElapsed - BlinkCloseSec - BlinkHoldSec) / BlinkOpenSec;
        float easeOut = 1.0f - ((1.0f - openT) * (1.0f - openT));
        return _blinkDepth * (1.0f - easeOut);
    }

    private void StartBlink(bool allowDouble)
    {
        _inBlink = true;
        _blinkElapsed = 0.0f;
        float roll = NextUnit();
        _blinkDepth = roll < 0.14f ? NextRange(0.68f, 0.78f) : 1.0f;
        _pendingDoubleBlink = allowDouble && roll > 0.93f;
    }

    private EyePose ComposePose(float blinkAmount)
    {
        float driftX = IsSettled ? 0.0f : _ouFastX + _ouSlowX;
        float driftY = IsSettled ? 0.0f : _ouFastY + _ouSlowY;

        float baseX = CurrentGazeX + _microX + driftX;
        float baseY = CurrentGazeY + _microY + driftY + (blinkAmount * 0.06f);

        float leftX = Math.Clamp(baseX + _expressions.Convergence, -MaxGazeX, MaxGazeX);
        float rightX = Math.Clamp(baseX - _expressions.Convergence, -MaxGazeX, MaxGazeX);
        float eyeY = Math.Clamp(baseY, -MaxGazeDown, MaxGazeUp);
        float browBias = IsSettled ? 0.0f : _browDrift;

        return _expressions.ComposePose(leftX, rightX, eyeY, blinkAmount, browBias);
    }

    private static float MoveTowardZero(float value, float step)
    {
        if (!float.IsFinite(value) || !float.IsFinite(step))
        {
            return 0.0f;
        }

        float next = value * (1.0f - step);
        return MathF.Abs(next) < SettledTolerance ? 0.0f : next;
    }

    private static float ClampFinite(float value, float min, float max, float fallback) =>
        float.IsFinite(value) ? Math.Clamp(value, min, max) : fallback;

    private float NextUnit()
    {
        uint randomBits = _rngState;
        randomBits ^= randomBits << 13;
        randomBits ^= randomBits >> 17;
        randomBits ^= randomBits << 5;
        _rngState = randomBits;
        return (randomBits & 0x00FFFFFFu) / 16777216.0f;
    }

    private float NextSigned() => (NextUnit() * 2.0f) - 1.0f;

    private float NextRange(float min, float max) => min + ((max - min) * NextUnit());
}
