namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

internal sealed class EyeExpressionBlender
{
    private const float SettledTolerance = 0.002f;
    private const float RestingPupilMm = 4.5f;

    private readonly float _expressionStrength;
    private float _pupilMm = RestingPupilMm;
    private float _speechFast;
    private float _speechSlow;
    private float _squintLeft;
    private float _squintRight;
    private float _wide;
    private float _lidSoftness;
    private float _browInnerUp;
    private float _browOuterUpLeft;
    private float _browOuterUpRight;
    private float _browLowererLeft;
    private float _browLowererRight;
    private float _browPinch;

    public EyeExpressionBlender(float expressionStrength)
    {
        _expressionStrength = ClampFinite(expressionStrength, 0.5f, 2.0f, 1.0f);
    }

    public float Convergence { get; private set; }

    public bool IsRestingSettled =>
        Convergence == 0.0f
        && _squintLeft == 0.0f
        && _squintRight == 0.0f
        && _wide == 0.0f
        && _lidSoftness == 0.0f
        && _browInnerUp == 0.0f
        && _browOuterUpLeft == 0.0f
        && _browOuterUpRight == 0.0f
        && _browLowererLeft == 0.0f
        && _browLowererRight == 0.0f
        && _browPinch == 0.0f
        && _pupilMm == RestingPupilMm;

    public void Reset()
    {
        _pupilMm = RestingPupilMm;
        Convergence = 0.0f;
        _speechFast = 0.0f;
        _speechSlow = 0.0f;
        _squintLeft = 0.0f;
        _squintRight = 0.0f;
        _wide = 0.0f;
        _lidSoftness = 0.0f;
        _browInnerUp = 0.0f;
        _browOuterUpLeft = 0.0f;
        _browOuterUpRight = 0.0f;
        _browLowererLeft = 0.0f;
        _browLowererRight = 0.0f;
        _browPinch = 0.0f;
    }

    public void StepResting(float step)
    {
        if (!float.IsFinite(step))
        {
            return;
        }

        float clampedStep = Math.Clamp(step, 0.0f, 1.0f);
        Convergence = MoveTowardZero(Convergence, clampedStep);
        _squintLeft = MoveTowardZero(_squintLeft, clampedStep);
        _squintRight = MoveTowardZero(_squintRight, clampedStep);
        _wide = MoveTowardZero(_wide, clampedStep);
        _lidSoftness = MoveTowardZero(_lidSoftness, clampedStep);
        _browInnerUp = MoveTowardZero(_browInnerUp, clampedStep);
        _browOuterUpLeft = MoveTowardZero(_browOuterUpLeft, clampedStep);
        _browOuterUpRight = MoveTowardZero(_browOuterUpRight, clampedStep);
        _browLowererLeft = MoveTowardZero(_browLowererLeft, clampedStep);
        _browLowererRight = MoveTowardZero(_browLowererRight, clampedStep);
        _browPinch = MoveTowardZero(_browPinch, clampedStep);
        _pupilMm += (RestingPupilMm - _pupilMm) * clampedStep;
        if (MathF.Abs(_pupilMm - RestingPupilMm) < 0.02f)
        {
            _pupilMm = RestingPupilMm;
        }
    }

    public void Step(
        AttentionCommand command,
        VoiceContext voice,
        float currentGazeY,
        float blinkAmount,
        bool aversionActive,
        float dt)
    {
        float safeDt = ClampFinite(dt, 0.001f, 0.1f, 0.016f);
        float safeGazeY = ClampFinite(currentGazeY, -1.0f, 1.0f, 0.0f);
        float safeBlink = ClampFinite(blinkAmount, 0.0f, 1.0f, 0.0f);
        float safeLum = ClampFinite(command.FoveatedLuminance, 0.0f, 1.0f, 0.45f);
        float safeArousal = ClampFinite(command.Arousal, 0.0f, 1.0f, 0.0f);
        float safeConv = ClampFinite(command.Convergence, 0.0f, 0.25f, 0.0f);
        float safeSpeech = ClampFinite(voice.SpeechEnergy, 0.0f, 1.0f, 0.0f);
        VoiceEmotionState emo = SanitizeEmotion(voice.Emotion);

        float emoPupil = (emo.Surprise * 0.55f) + (emo.Fear * 0.65f) + (emo.Angry * 0.35f) + (emo.Happy * 0.25f) + (emo.Arousal * 0.35f);
        float targetPupil = 6.2f - (3.1f * safeLum) + (0.55f * safeArousal) + (0.32f * safeSpeech) + emoPupil;
        targetPupil = Math.Clamp(targetPupil, 2.8f, 7.2f);
        float pupilTau = targetPupil < _pupilMm ? 0.35f : 0.90f;
        _pupilMm += (targetPupil - _pupilMm) * (1.0f - MathF.Exp(-safeDt / pupilTau));

        float smoothFast = 1.0f - MathF.Exp(-safeDt / 0.065f);
        float smoothMed = 1.0f - MathF.Exp(-safeDt / 0.12f);
        float smoothSlow = 1.0f - MathF.Exp(-safeDt / 0.42f);

        Convergence += (safeConv - Convergence) * smoothMed;
        _speechFast += (safeSpeech - _speechFast) * smoothFast;
        _speechSlow += (safeSpeech - _speechSlow) * smoothSlow;
        float vocalBurst = Math.Clamp((_speechFast - _speechSlow) * 2.4f, 0.0f, 1.0f);

        StepEyeShapes(safeConv, safeArousal, voice, in emo, safeGazeY, safeBlink, vocalBurst, smoothFast);
        StepBrowShapes(safeConv, safeArousal, voice, in emo, safeGazeY, vocalBurst, aversionActive, smoothMed);
    }

    public EyePose ComposePose(float leftX, float rightX, float eyeY, float blinkAmount, float browBias)
    {
        float lidFollow = 1.0f - (0.34f * Math.Max(0.0f, -eyeY)) - _lidSoftness;
        float openBase = Math.Clamp(lidFollow * (1.0f - blinkAmount), 0.0f, 1.0f);
        float asym = blinkAmount > 0.01f ? 0.008f * MathF.Sin(blinkAmount * MathF.PI) : 0.0f;
        float leftOpen = Math.Clamp(openBase + asym, 0.0f, 1.0f);
        float rightOpen = Math.Clamp(openBase - asym, 0.0f, 1.0f);
        float innerL = Math.Clamp(_browInnerUp * (1.0f + browBias), 0.0f, 1.0f);
        float innerR = Math.Clamp(_browInnerUp * (1.0f - browBias), 0.0f, 1.0f);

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
            innerL,
            innerR,
            Math.Clamp(_browOuterUpLeft * (1.0f + browBias), 0.0f, 1.0f),
            Math.Clamp(_browOuterUpRight * (1.0f - browBias), 0.0f, 1.0f),
            _browLowererLeft,
            _browLowererRight,
            _browPinch,
            _browPinch);
    }

    private void StepEyeShapes(
        float convergence,
        float arousal,
        VoiceContext voice,
        in VoiceEmotionState emo,
        float currentGazeY,
        float blinkAmount,
        float vocalBurst,
        float smoothFast)
    {
        float gain = _expressionStrength;
        float focusSquint = convergence * 1.4f;
        float blinkScale = 1.0f - (blinkAmount * 0.70f);
        float smileSuppress = 1.0f - Math.Clamp((emo.Sad * 0.78f) + (emo.Fear * 0.60f) + (emo.Angry * 0.40f), 0.0f, 0.85f);
        float emoSquint = (emo.Happy * 0.42f) + (emo.Angry * 0.30f) + (emo.Disgust * 0.42f) + (emo.Contempt * 0.18f);
        float smileSquintL = SmoothStep(0.24f, 0.72f, voice.SmileLeft) * 0.58f * smileSuppress;
        float smileSquintR = SmoothStep(0.24f, 0.72f, voice.SmileRight) * 0.58f * smileSuppress;
        float targetSquintL = Math.Clamp((smileSquintL + focusSquint + emoSquint) * gain * blinkScale, 0.0f, 0.80f);
        float targetSquintR = Math.Clamp((smileSquintR + focusSquint + emoSquint) * gain * blinkScale, 0.0f, 0.80f);
        _squintLeft += (targetSquintL - _squintLeft) * smoothFast;
        _squintRight += (targetSquintR - _squintRight) * smoothFast;

        float smileDamp = 1.0f - (Math.Max(_squintLeft, _squintRight) * 0.65f);
        float upwardWide = SmoothStep(0.30f, 0.56f, currentGazeY) * 0.19f;
        float visualStartle = SmoothStep(0.45f, 0.95f, arousal);
        float emoWide = (emo.Surprise * 0.58f) + (emo.Fear * 0.50f);
        float burstWide = (vocalBurst * 0.18f) + (visualStartle * 0.09f);
        float targetWide = Math.Clamp((upwardWide + burstWide + emoWide) * gain * (1.0f - blinkAmount) * smileDamp, 0.0f, 0.78f);
        _wide += (targetWide - _wide) * smoothFast;

        float targetLidSoft = Math.Clamp(((emo.Sad * 0.14f) + (emo.Disgust * 0.10f) + (emo.Contempt * 0.08f) + (emo.Angry * 0.05f)) * gain, 0.0f, 0.22f);
        _lidSoftness += (targetLidSoft - _lidSoftness) * smoothFast;
    }

    private void StepBrowShapes(
        float convergence,
        float arousal,
        VoiceContext voice,
        in VoiceEmotionState emo,
        float currentGazeY,
        float vocalBurst,
        bool aversionActive,
        float smoothMed)
    {
        float gain = _expressionStrength;
        float speechBrow = (_speechSlow * 0.10f) + (vocalBurst * 0.34f);
        float gazeBrowUp = SmoothStep(0.28f, 0.56f, currentGazeY) * 0.15f;
        float visualStartle = SmoothStep(0.45f, 0.95f, arousal);
        float baseUp = gazeBrowUp + speechBrow + (visualStartle * 0.08f);

        float emoInnerUp = (emo.Sad * 0.58f) + (emo.Surprise * 0.60f) + (emo.Fear * 0.56f) + (emo.Happy * 0.18f);
        float emoOuterUpL = (emo.Surprise * 0.58f) + (emo.Fear * 0.24f) + (emo.Happy * 0.22f);
        float emoOuterUpR = emoOuterUpL + (emo.Contempt * 0.36f);
        float sadOuterSuppress = 1.0f - (emo.Sad * 0.78f);

        float targetInner = Math.Clamp((baseUp + emoInnerUp) * gain, 0.0f, 0.85f);
        float targetOuterL = Math.Clamp(((baseUp * 0.86f) + emoOuterUpL) * sadOuterSuppress * gain, 0.0f, 0.82f);
        float targetOuterR = Math.Clamp(((baseUp * 0.86f) + emoOuterUpR) * sadOuterSuppress * gain, 0.0f, 0.82f);

        float gazeBrowDown = SmoothStep(-0.22f, -0.58f, currentGazeY) * 0.10f;
        float thinkFurrow = aversionActive ? 0.08f : 0.0f;
        float effortFurrow = (SmoothStep(0.18f, 0.80f, voice.Effort) * 0.36f) + (convergence * 1.1f);
        float emoDown = (emo.Angry * 0.58f) + (emo.Disgust * 0.44f);
        float emoDownL = emoDown + (emo.Contempt * 0.22f);
        float emoDownR = emoDown;
        float downMask = 1.0f - (Math.Max(targetOuterL, targetOuterR) * 0.55f);

        float targetDownL = Math.Clamp((((gazeBrowDown + thinkFurrow + effortFurrow) * downMask) + emoDownL) * gain, 0.0f, 0.78f);
        float targetDownR = Math.Clamp((((gazeBrowDown + thinkFurrow + effortFurrow) * downMask) + emoDownR) * gain, 0.0f, 0.78f);
        float emoPinch = (emo.Angry * 0.54f) + (emo.Sad * 0.40f) + (emo.Fear * 0.44f) + (emo.Disgust * 0.40f);
        float targetPinch = Math.Clamp((((targetDownL + targetDownR) * 0.36f) + emoPinch) * gain, 0.0f, 0.78f);

        _browInnerUp += (targetInner - _browInnerUp) * smoothMed;
        _browOuterUpLeft += (targetOuterL - _browOuterUpLeft) * smoothMed;
        _browOuterUpRight += (targetOuterR - _browOuterUpRight) * smoothMed;
        _browLowererLeft += (targetDownL - _browLowererLeft) * smoothMed;
        _browLowererRight += (targetDownR - _browLowererRight) * smoothMed;
        _browPinch += (targetPinch - _browPinch) * smoothMed;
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

    private static float SmoothStep(float edge0, float edge1, float value)
    {
        if (!float.IsFinite(value))
        {
            return 0.0f;
        }

        float progress = Math.Clamp((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return progress * progress * (3.0f - (2.0f * progress));
    }

    private static float ClampFinite(float value, float min, float max, float fallback) =>
        float.IsFinite(value) ? Math.Clamp(value, min, max) : fallback;

    private static VoiceEmotionState SanitizeEmotion(in VoiceEmotionState emo) => new(
        ClampFinite(emo.Neutral, 0.0f, 1.0f, 1.0f),
        ClampFinite(emo.Happy, 0.0f, 1.0f, 0.0f),
        ClampFinite(emo.Angry, 0.0f, 1.0f, 0.0f),
        ClampFinite(emo.Sad, 0.0f, 1.0f, 0.0f),
        ClampFinite(emo.Contempt, 0.0f, 1.0f, 0.0f),
        ClampFinite(emo.Surprise, 0.0f, 1.0f, 0.0f),
        ClampFinite(emo.Fear, 0.0f, 1.0f, 0.0f),
        ClampFinite(emo.Disgust, 0.0f, 1.0f, 0.0f),
        ClampFinite(emo.Arousal, 0.0f, 1.0f, 0.0f));
}
