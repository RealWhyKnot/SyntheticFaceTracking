namespace SyntheticFaceTracking.FaceModule;

internal sealed class ExpressionShaper
{
    private const float GateLow = 0.025f;
    private const float GateHigh = 0.072f;
    private const float SoftKneeStart = 0.72f;
    private const float SoftCeiling = 0.96f;

    private readonly float[] _gains;
    private readonly float[] _baselineKnee;
    private readonly float _strength;

    public ExpressionShaper(IReadOnlyList<string> channels, float strength = 1.0f)
    {
        _strength = float.IsNaN(strength) ? 1.0f : Math.Clamp(strength, 0.5f, 2.0f);
        _gains = new float[channels.Count];
        _baselineKnee = new float[channels.Count];
        for (int index = 0; index < channels.Count; index++)
        {
            string name = channels[index];
            _gains[index] = BaseGainFor(name) * _strength;
            _baselineKnee[index] = BaselineKneeFor(name);
        }
    }

    public float Shape(int channel, float rawValue)
    {
        if (float.IsNaN(rawValue))
        {
            return 0.0f;
        }

        float intensity = Math.Clamp(rawValue, 0.0f, 1.0f);
        float knee = _baselineKnee[channel];
        if (knee > 0.0f)
        {
            return ShapeWithBaselineKnee(intensity, knee, _gains[channel]);
        }

        float gain = _gains[channel];
        if (gain <= 1.0f)
        {
            return intensity * gain;
        }

        if (intensity <= GateLow)
        {
            return intensity;
        }

        float blend = Math.Clamp((intensity - GateLow) / (GateHigh - GateLow), 0.0f, 1.0f);
        float smooth = blend * blend * (3.0f - (2.0f * blend));
        return SoftCompress(intensity * (1.0f + ((gain - 1.0f) * smooth)));
    }

    private float ShapeWithBaselineKnee(float intensity, float knee, float excessGain)
    {
        if (intensity <= GateLow)
        {
            return intensity;
        }

        float relaxed = intensity * (0.78f * Math.Min(1.0f, _strength));
        float excess = Math.Max(0.0f, intensity - knee);
        return SoftCompress(relaxed + (excess * excessGain));
    }

    private static float SoftCompress(float value)
    {
        if (value <= SoftKneeStart)
        {
            return value;
        }

        const float Headroom = SoftCeiling - SoftKneeStart;
        return SoftKneeStart + (Headroom * MathF.Tanh((value - SoftKneeStart) / Headroom));
    }

    private static float BaselineKneeFor(string channel) => channel switch
    {
        "mouthClose" => 0.062f,
        "mouthLowerDownLeft" or "mouthLowerDownRight" => 0.095f,
        "mouthSmileLeft" or "mouthSmileRight" => 0.155f,
        "cheekSquintLeft" or "cheekSquintRight" => 0.085f,
        "noseSneerLeft" or "noseSneerRight" => 0.065f,
        "mouthShrugUpper" => 0.065f,
        "mouthUpperUpLeft" or "mouthUpperUpRight" => 0.060f,
        "mouthFunnel" => 0.055f,
        "mouthPressLeft" or "mouthPressRight" => 0.055f,
        "mouthStretchLeft" or "mouthStretchRight" => 0.050f,
        "mouthRollLower" => 0.050f,
        _ => 0.0f,
    };

    private static float BaseGainFor(string channel) => channel switch
    {
        "jawOpen" => 2.55f,
        "mouthClose" => 2.65f,
        "mouthSmileLeft" or "mouthSmileRight" => 2.20f,
        "mouthLowerDownLeft" or "mouthLowerDownRight" => 2.15f,
        "mouthUpperUpLeft" or "mouthUpperUpRight" => 1.95f,
        "mouthPucker" => 3.10f,
        "mouthFunnel" => 1.55f,
        "cheekSquintLeft" or "cheekSquintRight" => 2.15f,
        "mouthRollLower" => 2.10f,
        "mouthRollUpper" => 2.20f,
        "mouthShrugUpper" => 1.55f,
        "mouthShrugLower" => 2.40f,
        "mouthStretchLeft" or "mouthStretchRight" => 2.00f,
        "mouthDimpleLeft" or "mouthDimpleRight" => 1.90f,
        "mouthFrownLeft" or "mouthFrownRight" => 2.60f,
        "noseSneerLeft" or "noseSneerRight" => 1.85f,
        "mouthPressLeft" or "mouthPressRight" => 1.85f,
        "jawForward" or "cheekPuff" => 2.60f,
        _ => 2.00f,
    };
}
