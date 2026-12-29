namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

internal sealed class OculomotorController
{
    private const float SaccadeTriggerDist = 0.072f;
    private const float SaccadeRefractoryDist = 0.20f;
    private const float SaccadeRefractorySec = 0.18f;
    private const float SaccadeRedirectDist = 0.20f;
    private const float GazeBlinkThreshold = 0.26f;
    private const float BlinkCloseSec = 0.062f;
    private const float BlinkHoldSec = 0.018f;
    private const float BlinkOpenSec = 0.132f;
    private const float SettledTolerance = 0.0005f;
    private const float MaxGazeX = 0.78f;
    private const float MaxGazeUp = 0.60f;
    private const float MaxGazeDown = 0.66f;

    private uint _rngState;
    private float _saccadeStartX;
    private float _saccadeStartY;
    private float _saccadeEndX;
    private float _saccadeEndY;
    private float _saccadeElapsed;
    private float _saccadeDuration;
    private float _saccadeOvershoot;
    private float _saccadeCooldownSec;
    private bool _inSaccade;

    private float _microX;
    private float _microY;
    private float _microTimerSec;
    private float _driftPhase;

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

    private readonly float _expressionStrength;
    private float _pupilMm = 4.5f;
    private float _convergence;
    private float _speechFast;
    private float _speechSlow;
    private float _squintLeft;
    private float _squintRight;
    private float _wide;
    private float _browUp;
    private float _browDown;

    public OculomotorController(uint seed = 0x1337C0DE, float expressionStrength = 1.0f)
    {
        _rngState = seed == 0 ? 1u : seed;
        _expressionStrength = Math.Clamp(expressionStrength, 0.5f, 2.0f);
        _blinkTimerSec = NextRange(2.8f, 5.4f);
        _microTimerSec = NextRange(0.9f, 2.2f);
        _nextAversionAtSec = NextRange(1.6f, 3.2f);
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
        ResetSocialAndAux();
        IsSettled = true;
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
    }

    private void ResetSocialAndAux()
    {
        _microX = 0.0f;
        _microY = 0.0f;
        _microTimerSec = NextRange(0.9f, 2.2f);
        _driftPhase = 0.0f;
        _triangleX = 0.0f;
        _triangleY = 0.0f;
        _triangleTimerSec = 0.65f;
        _triangleSpot = -1;
        _speakingStreakSec = 0.0f;
        _nextAversionAtSec = NextRange(1.6f, 3.2f);
        _aversionActive = false;
        _aversionRemainSec = 0.0f;
        _aversionTargetX = 0.0f;
        _aversionTargetY = 0.0f;
        _lastAversionSide = 1.0f;
        _pupilMm = 4.5f;
        _convergence = 0.0f;
        _speechFast = 0.0f;
        _speechSlow = 0.0f;
        _squintLeft = 0.0f;
        _squintRight = 0.0f;
        _wide = 0.0f;
        _browUp = 0.0f;
        _browDown = 0.0f;
    }

    public EyePose Step(AttentionCommand command, VoiceContext voice, float deltaSeconds)
    {
        float dt = Math.Clamp(deltaSeconds, 0.001f, 0.1f);
        if (command.IsResting)
        {
            return StepResting(dt);
        }

        IsSettled = false;
        StepSpeechAversion(command, voice, dt);
        StepFaceTriangle(command, dt);
        float offsetX = _aversionActive ? _aversionTargetX : _triangleX;
        float offsetY = _aversionActive ? _aversionTargetY : _triangleY;
        float desiredX = Math.Clamp(command.TargetX + command.StabilizationX + offsetX, -MaxGazeX, MaxGazeX);
        float desiredY = Math.Clamp(command.TargetY + command.StabilizationY + offsetY, -MaxGazeDown, MaxGazeUp);

        StepGaze(desiredX, desiredY, command, dt);
        float blinkAmount = StepBlink(command, voice, dt);
        StepPupilAndAuxShapes(command, voice, blinkAmount, dt);

        return ComposePose(blinkAmount);
    }

    private EyePose StepResting(float dt)
    {
        _inSaccade = false;
        _saccadeCooldownSec = 0.0f;
        _inBlink = false;
        _pendingDoubleBlink = false;
        _wasSpeaking = false;
        _aversionActive = false;
        _aversionRemainSec = 0.0f;
        _speakingStreakSec = 0.0f;
        _triangleX = 0.0f;
        _triangleY = 0.0f;

        float step = 1.0f - MathF.Exp(-dt / 0.14f);
        CurrentGazeX = MoveTowardZero(CurrentGazeX, step);
        CurrentGazeY = MoveTowardZero(CurrentGazeY, step);
        _microX = MoveTowardZero(_microX, step);
        _microY = MoveTowardZero(_microY, step);
        _convergence = MoveTowardZero(_convergence, step);
        _squintLeft = MoveTowardZero(_squintLeft, step);
        _squintRight = MoveTowardZero(_squintRight, step);
        _wide = MoveTowardZero(_wide, step);
        _browUp = MoveTowardZero(_browUp, step);
        _browDown = MoveTowardZero(_browDown, step);
        _speechFast = MoveTowardZero(_speechFast, step);
        _speechSlow = MoveTowardZero(_speechSlow, step);

        float pupilErr = 4.5f - _pupilMm;
        _pupilMm = MathF.Abs(pupilErr) < SettledTolerance ? 4.5f : _pupilMm + (pupilErr * step);

        IsSettled = CurrentGazeX == 0.0f
            && CurrentGazeY == 0.0f
            && _microX == 0.0f
            && _microY == 0.0f
            && _convergence == 0.0f
            && _squintLeft == 0.0f
            && _squintRight == 0.0f
            && _wide == 0.0f
            && _browUp == 0.0f
            && _browDown == 0.0f
            && _pupilMm == 4.5f;

        return ComposePose(0.0f);
    }

    private void StepGaze(float desiredX, float desiredY, AttentionCommand command, float dt)
    {
        _saccadeCooldownSec = Math.Max(0.0f, _saccadeCooldownSec - dt);
        float dx = desiredX - CurrentGazeX;
        float dy = desiredY - CurrentGazeY;
        float dist = MathF.Sqrt((dx * dx) + (dy * dy));
        float triggerDist = _saccadeCooldownSec > 0.0f ? SaccadeRefractoryDist : SaccadeTriggerDist;

        if (_inSaccade)
        {
            float endErrX = desiredX - _saccadeEndX;
            float endErrY = desiredY - _saccadeEndY;
            if (MathF.Sqrt((endErrX * endErrX) + (endErrY * endErrY)) > SaccadeRedirectDist)
            {
                BeginSaccade(desiredX, desiredY, dist);
            }
        }
        else if (dist >= triggerDist)
        {
            BeginSaccade(desiredX, desiredY, dist);
        }

        if (_inSaccade)
        {
            AdvanceSaccade(dt);
        }
        else
        {
            float tau = command.IsTrackingActive ? 0.048f : 0.105f;
            float follow = 1.0f - MathF.Exp(-dt / tau);
            CurrentGazeX = Math.Clamp(CurrentGazeX + (dx * follow) + (command.VelocityX * dt * 0.40f), -MaxGazeX, MaxGazeX);
            CurrentGazeY = Math.Clamp(CurrentGazeY + (dy * follow) + (command.VelocityY * dt * 0.40f), -MaxGazeDown, MaxGazeUp);
        }

        StepMicroMotion(dt);
    }

    private void StepFaceTriangle(AttentionCommand command, float dt)
    {
        if (!command.IsFaceAnchor || command.IsMenuMode || _aversionActive)
        {
            float decay = MathF.Exp(-dt / 0.14f);
            _triangleX *= decay;
            _triangleY *= decay;
            _triangleTimerSec = Math.Min(_triangleTimerSec, 0.75f);
            return;
        }

        _triangleTimerSec -= dt;
        if (_triangleTimerSec > 0.0f)
        {
            return;
        }

        _triangleTimerSec = NextRange(0.75f, 1.75f);
        float span = Math.Clamp(command.FaceEyeHalfSpanX * 0.65f, 0.024f, 0.078f);
        float roll = NextUnit();
        int nextSpot = _triangleSpot switch
        {
            0 => roll < 0.78f ? 1 : 2,
            1 => roll < 0.78f ? 0 : 2,
            2 => roll < 0.50f ? 0 : 1,
            _ => roll < 0.50f ? 0 : 1,
        };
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
        if (command.IsMenuMode || command.IsResting)
        {
            _aversionActive = false;
            _aversionRemainSec = 0.0f;
            _speakingStreakSec = 0.0f;
            return;
        }

        bool speakingNow = voice.SpeechEnergy > 0.22f;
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
                _nextAversionAtSec = NextRange(2.2f, 4.4f);
            }

            return;
        }

        if (_speakingStreakSec >= _nextAversionAtSec)
        {
            _aversionActive = true;
            _aversionRemainSec = NextRange(0.55f, 1.20f);
            _lastAversionSide = NextUnit() < 0.72f ? -_lastAversionSide : _lastAversionSide;
            _aversionTargetX = _lastAversionSide * NextRange(0.16f, 0.25f);
            _aversionTargetY = NextRange(0.06f, 0.14f);
            if (!_inBlink && _sinceLastBlinkSec >= 1.1f && NextUnit() < 0.38f)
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
        _saccadeOvershoot = distance > 0.24f ? 0.042f : 0.0f;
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
        float smooth = progress * progress * progress * (10.0f + (progress * (-15.0f + (6.0f * progress))));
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
        _driftPhase += dt;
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

        bool speakingNow = voice.SpeechEnergy > 0.22f;
        if (_wasSpeaking && !speakingNow && !_inBlink && _sinceLastBlinkSec >= 1.8f && NextUnit() < 0.45f)
        {
            _blinkTimerSec = Math.Min(_blinkTimerSec, NextRange(0.05f, 0.24f));
        }

        _wasSpeaking = speakingNow;

        if (command.SceneCutOccurred && !_inBlink && _sinceLastBlinkSec >= 0.75f && NextUnit() < 0.55f)
        {
            StartBlink(allowDouble: false);
        }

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
            if (_pendingDoubleBlink)
            {
                _pendingDoubleBlink = false;
                _blinkTimerSec = NextRange(0.14f, 0.22f);
            }
            else
            {
                _blinkTimerSec = NextRange(2.8f, 6.2f);
            }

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
        _blinkDepth = roll < 0.14f ? NextRange(0.58f, 0.72f) : 1.0f;
        _pendingDoubleBlink = allowDouble && roll > 0.93f;
    }

    private void StepPupilAndAuxShapes(AttentionCommand command, VoiceContext voice, float blinkAmount, float dt)
    {
        float targetPupil = 6.2f - (3.1f * Math.Clamp(command.FoveatedLuminance, 0.0f, 1.0f))
            + (0.55f * command.Arousal)
            + (0.32f * voice.SpeechEnergy);
        targetPupil = Math.Clamp(targetPupil, 2.8f, 7.2f);
        float pupilTau = targetPupil < _pupilMm ? 0.35f : 0.90f;
        _pupilMm += (targetPupil - _pupilMm) * (1.0f - MathF.Exp(-dt / pupilTau));

        float smoothFast = 1.0f - MathF.Exp(-dt / 0.065f);
        float smoothMed = 1.0f - MathF.Exp(-dt / 0.12f);
        float smoothSlow = 1.0f - MathF.Exp(-dt / 0.42f);

        _convergence += (command.Convergence - _convergence) * smoothMed;
        _speechFast += (voice.SpeechEnergy - _speechFast) * smoothFast;
        _speechSlow += (voice.SpeechEnergy - _speechSlow) * smoothSlow;
        float vocalBurst = Math.Clamp((_speechFast - _speechSlow) * 2.4f, 0.0f, 1.0f);

        StepLidAndBrowShapes(command, voice, blinkAmount, vocalBurst, smoothFast, smoothMed);
    }

    private void StepLidAndBrowShapes(
        AttentionCommand command,
        VoiceContext voice,
        float blinkAmount,
        float vocalBurst,
        float smoothFast,
        float smoothMed)
    {
        float gain = _expressionStrength;
        float focusSquint = (command.Convergence * 2.6f) + (command.IsMenuMode ? 0.08f : 0.0f);
        float blinkScale = 1.0f - (blinkAmount * 0.70f);
        float smileSquintL = SmoothStep(0.18f, 0.65f, voice.SmileLeft) * 0.66f;
        float smileSquintR = SmoothStep(0.18f, 0.65f, voice.SmileRight) * 0.66f;
        float targetSquintL = Math.Clamp((smileSquintL + focusSquint) * gain * blinkScale, 0.0f, 0.72f);
        float targetSquintR = Math.Clamp((smileSquintR + focusSquint) * gain * blinkScale, 0.0f, 0.72f);
        _squintLeft += (targetSquintL - _squintLeft) * smoothFast;
        _squintRight += (targetSquintR - _squintRight) * smoothFast;

        float smileDamp = 1.0f - (Math.Max(_squintLeft, _squintRight) * 0.65f);
        float upwardWide = SmoothStep(0.08f, 0.50f, CurrentGazeY) * 0.38f;
        float burstWide = (vocalBurst * 0.24f) + (command.Arousal * 0.30f);
        float targetWide = Math.Clamp((upwardWide + burstWide) * gain * (1.0f - blinkAmount) * smileDamp, 0.0f, 0.62f);
        _wide += (targetWide - _wide) * smoothFast;

        float listenBreath = command.IsFaceAnchor ? (0.5f + (0.5f * MathF.Sin(_driftPhase * 0.95f))) * 0.04f : 0.0f;
        float speechBrow = (_speechSlow * 0.28f) + (vocalBurst * 0.38f);
        float gazeBrowUp = SmoothStep(0.06f, 0.48f, CurrentGazeY) * 0.30f;
        float targetBrowUp = Math.Clamp((gazeBrowUp + speechBrow + (command.Arousal * 0.26f) + listenBreath) * gain, 0.0f, 0.66f);

        float gazeBrowDown = SmoothStep(-0.14f, -0.54f, CurrentGazeY) * 0.16f;
        float thinkFurrow = _aversionActive ? 0.15f : 0.0f;
        float effortFurrow = (voice.Effort * 0.36f) + (command.IsMenuMode ? 0.10f : 0.0f) + (command.Convergence * 2.2f);
        float rawBrowDown = (gazeBrowDown + thinkFurrow + effortFurrow) * gain;
        float targetBrowDown = Math.Clamp(rawBrowDown * (1.0f - (targetBrowUp * 0.65f)), 0.0f, 0.48f);

        _browUp += (targetBrowUp - _browUp) * smoothMed;
        _browDown += (targetBrowDown - _browDown) * smoothMed;
    }

    private EyePose ComposePose(float blinkAmount)
    {
        float driftX = IsSettled ? 0.0f : (MathF.Sin(_driftPhase * 0.73f) * 0.005f) + (MathF.Sin(_driftPhase * 1.91f) * 0.003f);
        float driftY = IsSettled ? 0.0f : (MathF.Cos(_driftPhase * 0.59f) * 0.004f) + (MathF.Sin(_driftPhase * 1.37f) * 0.002f);

        float baseX = CurrentGazeX + _microX + driftX;
        float baseY = CurrentGazeY + _microY + driftY + (blinkAmount * 0.06f);

        float leftX = Math.Clamp(baseX + _convergence, -MaxGazeX, MaxGazeX);
        float rightX = Math.Clamp(baseX - _convergence, -MaxGazeX, MaxGazeX);
        float eyeY = Math.Clamp(baseY, -MaxGazeDown, MaxGazeUp);

        float lidFollow = 1.0f - (0.34f * Math.Max(0.0f, -eyeY));
        float openBase = Math.Clamp(lidFollow * (1.0f - blinkAmount), 0.0f, 1.0f);
        float asym = blinkAmount > 0.01f ? 0.008f * MathF.Sin(blinkAmount * MathF.PI) : 0.0f;
        float leftOpen = Math.Clamp(openBase + asym, 0.0f, 1.0f);
        float rightOpen = Math.Clamp(openBase - asym, 0.0f, 1.0f);
        float browBias = IsSettled ? 0.0f : MathF.Sin(_driftPhase * 0.41f) * 0.045f;
        float browUpL = Math.Clamp(_browUp * (1.0f + browBias), 0.0f, 1.0f);
        float browUpR = Math.Clamp(_browUp * (1.0f - browBias), 0.0f, 1.0f);

        return new EyePose(
            leftX,
            eyeY,
            rightX,
            eyeY,
            leftOpen,
            rightOpen,
            _pupilMm,
            _wide,
            _wide,
            _squintLeft,
            _squintRight,
            browUpL,
            browUpR,
            browUpL * 0.86f,
            browUpR * 0.86f,
            _browDown,
            _browDown,
            _browDown * 0.72f,
            _browDown * 0.72f);
    }

    private static float MoveTowardZero(float value, float step)
    {
        float next = value * (1.0f - step);
        return MathF.Abs(next) < SettledTolerance ? 0.0f : next;
    }

    private static float SmoothStep(float edge0, float edge1, float value)
    {
        float progress = Math.Clamp((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return progress * progress * (3.0f - (2.0f * progress));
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
}
