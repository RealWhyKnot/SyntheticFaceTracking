using SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class VoiceEmotionTracker
{
    private const float BlockSeconds = 0.020f;
    private const float AttackTauSec = 0.16f;
    private const float ReleaseTauSec = 0.90f;
    private const float SilenceDecayTauSec = 1.35f;
    private const float EmotionGateLow = 0.26f;
    private const float EmotionGateHigh = 0.64f;
    private const float NeutralSuppressWeight = 0.72f;
    private const float TargetSpeechRms = 0.08f;
    private const float AgcMinRms = 0.002f;
    private const float AgcFloorRms = 0.004f;
    private const float AgcMinGain = 0.25f;
    private const float AgcMaxGain = 12.0f;
    private const float AgcSteadyAlpha = 0.007968f;
    private const float CmnUpdateMinRms = 0.004f;

    private readonly FaceNetwork _network;
    private readonly float[] _sanitizedBlock = new float[MelFeatures.BlockSamples];
    private readonly float[] _logits = new float[VoiceEmotionModel.OutputCount];
    private readonly float[] _probs = new float[VoiceEmotionModel.EmotionCount];

    private float _speechRmsEma = TargetSpeechRms;
    private int _speechBlocks;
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
        _speechRmsEma = TargetSpeechRms;
        _speechBlocks = 0;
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
        float agcRms = PrepareBlock(block, speechActive);
        bool updateCmn = speechActive && agcRms >= CmnUpdateMinRms;

        _network.Step(_sanitizedBlock, _logits, updateCmn);
        if (!speechActive)
        {
            DecayTowardCalm(BlockSeconds);
            return;
        }

        ComputeSoftmax(_logits.AsSpan(0, VoiceEmotionModel.EmotionCount), _probs);
        float rawNeutral = _probs[0];
        float rawArousal = Sigmoid(_logits[VoiceEmotionModel.EmotionCount]);
        float expressGate = 1.0f - (SmoothStep(0.55f, 0.90f, rawNeutral) * NeutralSuppressWeight);

        _happy = Smooth(_happy, GateEmotion(_probs[1]) * expressGate, BlockSeconds);
        _angry = Smooth(_angry, GateEmotion(_probs[2]) * expressGate, BlockSeconds);
        _sad = Smooth(_sad, GateEmotion(_probs[3]) * expressGate, BlockSeconds);
        _contempt = Smooth(_contempt, GateEmotion(_probs[4]) * expressGate, BlockSeconds);
        _surprise = Smooth(_surprise, GateEmotion(_probs[5]) * expressGate, BlockSeconds);
        _fear = Smooth(_fear, GateEmotion(_probs[6]) * expressGate, BlockSeconds);
        _disgust = Smooth(_disgust, GateEmotion(_probs[7]) * expressGate, BlockSeconds);
        float targetArousal = Math.Clamp(rawArousal * (0.35f + (0.65f * expressGate)), 0.0f, 1.0f);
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

    private float PrepareBlock(ReadOnlySpan<float> block, bool speechActive)
    {
        float rawSumSq = 0.0f;
        for (int index = 0; index < block.Length; index++)
        {
            float sample = block[index];
            float clean = float.IsFinite(sample) ? Math.Clamp(sample, -16.0f, 16.0f) : 0.0f;
            _sanitizedBlock[index] = clean;
            rawSumSq += clean * clean;
        }

        float rawRms = MathF.Sqrt(rawSumSq / block.Length);
        if (speechActive && rawRms >= AgcMinRms)
        {
            if (_speechBlocks < int.MaxValue)
            {
                _speechBlocks++;
            }

            float alpha = MathF.Max(AgcSteadyAlpha, 1.0f / (_speechBlocks + 4));
            _speechRmsEma += alpha * (MathF.Min(rawRms, 1.0f) - _speechRmsEma);
        }

        float gain = Math.Clamp(TargetSpeechRms / MathF.Max(_speechRmsEma, AgcFloorRms), AgcMinGain, AgcMaxGain);
        float scaledSumSq = 0.0f;
        for (int index = 0; index < _sanitizedBlock.Length; index++)
        {
            float scaled = Math.Clamp(_sanitizedBlock[index] * gain, -1.0f, 1.0f);
            _sanitizedBlock[index] = scaled;
            scaledSumSq += scaled * scaled;
        }

        return MathF.Sqrt(scaledSumSq / _sanitizedBlock.Length);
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
