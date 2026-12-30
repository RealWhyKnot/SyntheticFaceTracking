using SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class VoiceEmotionTracker
{
    private const float BlockSeconds = 0.020f;
    private const float AttackTauSec = 0.28f;
    private const float ReleaseTauSec = 0.85f;
    private const float SilenceDecayTauSec = 1.15f;
    private const float EmotionGateLow = 0.28f;
    private const float EmotionGateHigh = 0.68f;
    private const float NeutralSuppressWeight = 0.72f;

    private readonly FaceNetwork _network;
    private readonly float[] _sanitizedBlock = new float[MelFeatures.BlockSamples];
    private readonly float[] _logits = new float[VoiceEmotionModel.OutputCount];
    private readonly float[] _probs = new float[VoiceEmotionModel.EmotionCount];

    private float _neutral = 1.0f;
    private float _happy;
    private float _angry;
    private float _sad;
    private float _contempt;
    private float _surprise;
    private float _fear;
    private float _disgust;
    private float _arousal;

    public VoiceEmotionTracker(VoiceEmotionModel model)
    {
        _network = new FaceNetwork(model.Members);
    }

    public VoiceEmotionState Current => new(
        _neutral,
        _happy,
        _angry,
        _sad,
        _contempt,
        _surprise,
        _fear,
        _disgust,
        _arousal);

    public ReadOnlySpan<float> RawLogits => _logits;

    public void Reset()
    {
        _network.Reset();
        Array.Clear(_logits);
        Array.Clear(_probs);
        _neutral = 1.0f;
        _happy = 0.0f;
        _angry = 0.0f;
        _sad = 0.0f;
        _contempt = 0.0f;
        _surprise = 0.0f;
        _fear = 0.0f;
        _disgust = 0.0f;
        _arousal = 0.0f;
    }

    public void DecayHiddenState(float factor) => _network.DecayHiddenState(factor);

    public void Step(ReadOnlySpan<float> block, bool speechActive)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(block.Length, _sanitizedBlock.Length, nameof(block));
        for (int index = 0; index < block.Length; index++)
        {
            float sample = block[index];
            _sanitizedBlock[index] = float.IsFinite(sample) ? Math.Clamp(sample, -16.0f, 16.0f) : 0.0f;
        }

        _network.Step(_sanitizedBlock, _logits);
        if (!speechActive)
        {
            DecayTowardCalm(BlockSeconds);
            return;
        }

        ComputeSoftmax(_logits.AsSpan(0, VoiceEmotionModel.EmotionCount), _probs);
        float rawNeutral = _probs[0];
        float rawArousal = Sigmoid(_logits[VoiceEmotionModel.EmotionCount]);
        float expressGate = 1.0f - (SmoothStep(0.55f, 0.90f, rawNeutral) * NeutralSuppressWeight);

        float targetHappy = GateEmotion(_probs[1]) * expressGate;
        float targetAngry = GateEmotion(_probs[2]) * expressGate;
        float targetSad = GateEmotion(_probs[3]) * expressGate;
        float targetContempt = GateEmotion(_probs[4]) * expressGate;
        float targetSurprise = GateEmotion(_probs[5]) * expressGate;
        float targetFear = GateEmotion(_probs[6]) * expressGate;
        float targetDisgust = GateEmotion(_probs[7]) * expressGate;
        float targetArousal = Math.Clamp(rawArousal * (0.35f + (0.65f * expressGate)), 0.0f, 1.0f);

        _happy = Smooth(_happy, targetHappy, BlockSeconds);
        _angry = Smooth(_angry, targetAngry, BlockSeconds);
        _sad = Smooth(_sad, targetSad, BlockSeconds);
        _contempt = Smooth(_contempt, targetContempt, BlockSeconds);
        _surprise = Smooth(_surprise, targetSurprise, BlockSeconds);
        _fear = Smooth(_fear, targetFear, BlockSeconds);
        _disgust = Smooth(_disgust, targetDisgust, BlockSeconds);
        _arousal = Smooth(_arousal, targetArousal, BlockSeconds);
        _neutral = Math.Clamp(1.0f - MaxExpressive(), 0.0f, 1.0f);
    }

    public void DecayTowardCalm(float deltaSeconds)
    {
        if (!float.IsFinite(deltaSeconds) || deltaSeconds <= 0.0f)
        {
            return;
        }

        float dt = Math.Clamp(deltaSeconds, 0.0f, 0.5f);

        float keep = MathF.Exp(-dt / SilenceDecayTauSec);
        _happy = SnapZero(_happy * keep);
        _angry = SnapZero(_angry * keep);
        _sad = SnapZero(_sad * keep);
        _contempt = SnapZero(_contempt * keep);
        _surprise = SnapZero(_surprise * keep);
        _fear = SnapZero(_fear * keep);
        _disgust = SnapZero(_disgust * keep);
        _arousal = SnapZero(_arousal * keep);
        _neutral = Math.Clamp(1.0f - MaxExpressive(), 0.0f, 1.0f);
    }

    private float MaxExpressive() =>
        Math.Max(
            Math.Max(Math.Max(_happy, _angry), Math.Max(_sad, _contempt)),
            Math.Max(Math.Max(_surprise, _fear), _disgust));

    private static float Smooth(float current, float target, float dt)
    {
        float tau = target > current ? AttackTauSec : ReleaseTauSec;
        float alpha = 1.0f - MathF.Exp(-dt / tau);
        return SnapZero(current + ((target - current) * alpha));
    }

    private static float SnapZero(float value) => value < 0.002f ? 0.0f : value;

    private static float GateEmotion(float probability) =>
        SmoothStep(EmotionGateLow, EmotionGateHigh, probability);

    private static float SmoothStep(float edge0, float edge1, float value)
    {
        if (!float.IsFinite(value))
        {
            return 0.0f;
        }

        float progress = Math.Clamp((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return progress * progress * (3.0f - (2.0f * progress));
    }

    private static float Sigmoid(float value)
    {
        if (!float.IsFinite(value))
        {
            return 0.0f;
        }

        float clamped = Math.Clamp(value, -20.0f, 20.0f);
        return 1.0f / (1.0f + MathF.Exp(-clamped));
    }

    private static void ComputeSoftmax(ReadOnlySpan<float> logits, Span<float> probs)
    {
        float maxVal = float.NegativeInfinity;
        for (int index = 0; index < logits.Length; index++)
        {
            float logit = float.IsFinite(logits[index]) ? logits[index] : -20.0f;
            if (logit > maxVal)
            {
                maxVal = logit;
            }
        }

        float sum = 0.0f;
        for (int index = 0; index < logits.Length; index++)
        {
            float logit = float.IsFinite(logits[index]) ? logits[index] : -20.0f;
            float expVal = MathF.Exp(Math.Clamp(logit - maxVal, -30.0f, 0.0f));
            probs[index] = expVal;
            sum += expVal;
        }

        if (sum <= 0.0f || !float.IsFinite(sum))
        {
            probs.Clear();
            probs[0] = 1.0f;
            return;
        }

        float invSum = 1.0f / sum;
        for (int index = 0; index < probs.Length; index++)
        {
            probs[index] *= invSum;
        }
    }
}
