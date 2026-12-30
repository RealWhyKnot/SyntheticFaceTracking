using SyntheticFaceTracking.FaceModule.Eye.Oculomotor;
using VRCFaceTracking.Core.Params.Data;
using VRCFaceTracking.Core.Params.Expressions;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class ExpressionMapper
{
    private static readonly ExpressionLink[] Links =
    [
        new("jawOpen", UnifiedExpressions.JawOpen),
        new("jawLeft", UnifiedExpressions.JawLeft),
        new("jawRight", UnifiedExpressions.JawRight),
        new("jawForward", UnifiedExpressions.JawForward),
        new("mouthClose", UnifiedExpressions.MouthClosed),
        new("mouthLeft", UnifiedExpressions.MouthUpperLeft),
        new("mouthLeft", UnifiedExpressions.MouthLowerLeft),
        new("mouthRight", UnifiedExpressions.MouthUpperRight),
        new("mouthRight", UnifiedExpressions.MouthLowerRight),
        new("mouthSmileLeft", UnifiedExpressions.MouthCornerPullLeft),
        new("mouthSmileLeft", UnifiedExpressions.MouthCornerSlantLeft),
        new("mouthSmileRight", UnifiedExpressions.MouthCornerPullRight),
        new("mouthSmileRight", UnifiedExpressions.MouthCornerSlantRight),
        new("mouthFrownLeft", UnifiedExpressions.MouthFrownLeft),
        new("mouthFrownRight", UnifiedExpressions.MouthFrownRight),
        new("mouthLowerDownLeft", UnifiedExpressions.MouthLowerDownLeft),
        new("mouthLowerDownRight", UnifiedExpressions.MouthLowerDownRight),
        new("mouthUpperUpLeft", UnifiedExpressions.MouthUpperUpLeft),
        new("mouthUpperUpLeft", UnifiedExpressions.MouthUpperDeepenLeft),
        new("mouthUpperUpRight", UnifiedExpressions.MouthUpperUpRight),
        new("mouthUpperUpRight", UnifiedExpressions.MouthUpperDeepenRight),
        new("mouthShrugUpper", UnifiedExpressions.MouthRaiserUpper),
        new("mouthShrugLower", UnifiedExpressions.MouthRaiserLower),
        new("mouthDimpleLeft", UnifiedExpressions.MouthDimpleLeft),
        new("mouthDimpleRight", UnifiedExpressions.MouthDimpleRight),
        new("mouthPressLeft", UnifiedExpressions.MouthPressLeft),
        new("mouthPressRight", UnifiedExpressions.MouthPressRight),
        new("mouthStretchLeft", UnifiedExpressions.MouthStretchLeft),
        new("mouthStretchRight", UnifiedExpressions.MouthStretchRight),
        new("mouthPucker", UnifiedExpressions.LipPuckerUpperRight),
        new("mouthPucker", UnifiedExpressions.LipPuckerLowerRight),
        new("mouthPucker", UnifiedExpressions.LipPuckerUpperLeft),
        new("mouthPucker", UnifiedExpressions.LipPuckerLowerLeft),
        new("mouthFunnel", UnifiedExpressions.LipFunnelUpperLeft),
        new("mouthFunnel", UnifiedExpressions.LipFunnelUpperRight),
        new("mouthFunnel", UnifiedExpressions.LipFunnelLowerLeft),
        new("mouthFunnel", UnifiedExpressions.LipFunnelLowerRight),
        new("mouthRollLower", UnifiedExpressions.LipSuckLowerLeft),
        new("mouthRollLower", UnifiedExpressions.LipSuckLowerRight),
        new("mouthRollUpper", UnifiedExpressions.LipSuckUpperLeft),
        new("mouthRollUpper", UnifiedExpressions.LipSuckUpperRight),
        new("cheekPuff", UnifiedExpressions.CheekPuffLeft),
        new("cheekPuff", UnifiedExpressions.CheekPuffRight),
        new("cheekSquintLeft", UnifiedExpressions.CheekSquintLeft),
        new("cheekSquintRight", UnifiedExpressions.CheekSquintRight),
        new("noseSneerLeft", UnifiedExpressions.NoseSneerLeft),
        new("noseSneerRight", UnifiedExpressions.NoseSneerRight),
    ];

    private static readonly int[] ZeroedShapes =
    [
        (int)UnifiedExpressions.CheekSuckLeft,
        (int)UnifiedExpressions.CheekSuckRight,
        (int)UnifiedExpressions.MouthTightenerLeft,
        (int)UnifiedExpressions.MouthTightenerRight,
        (int)UnifiedExpressions.TongueOut,
        (int)UnifiedExpressions.TongueCurlUp,
    ];

    private readonly (int Channel, int Shape)[] _direct;
    private readonly int _jawOpenChannel;
    private readonly int _mouthFunnelChannel;
    private readonly int _mouthLowerDownLeftChannel;
    private readonly int _mouthLowerDownRightChannel;
    private readonly int _mouthUpperUpLeftChannel;
    private readonly int _mouthUpperUpRightChannel;
    private readonly int _smileLeftChannel;
    private readonly int _smileRightChannel;
    private readonly int _cheekSquintLeftChannel;
    private readonly int _cheekSquintRightChannel;
    private readonly int _frownLeftChannel;
    private readonly int _frownRightChannel;
    private readonly int _sneerLeftChannel;
    private readonly int _sneerRightChannel;
    private readonly int _pressLeftChannel;
    private readonly int _pressRightChannel;

    public ExpressionMapper(IReadOnlyList<string> channels)
    {
        var index = new Dictionary<string, int>(channels.Count, StringComparer.Ordinal);
        for (int position = 0; position < channels.Count; position++)
        {
            if (!index.TryAdd(channels[position], position))
            {
                throw new InvalidDataException("the model has duplicate output channels");
            }
        }

        _direct = [.. Links.Select(link => (Find(index, link.Channel), (int)link.Shape))];
        _jawOpenChannel = Find(index, "jawOpen");
        _mouthFunnelChannel = Find(index, "mouthFunnel");
        _mouthLowerDownLeftChannel = Find(index, "mouthLowerDownLeft");
        _mouthLowerDownRightChannel = Find(index, "mouthLowerDownRight");
        _mouthUpperUpLeftChannel = Find(index, "mouthUpperUpLeft");
        _mouthUpperUpRightChannel = Find(index, "mouthUpperUpRight");
        _smileLeftChannel = Find(index, "mouthSmileLeft");
        _smileRightChannel = Find(index, "mouthSmileRight");
        _cheekSquintLeftChannel = Find(index, "cheekSquintLeft");
        _cheekSquintRightChannel = Find(index, "cheekSquintRight");
        _frownLeftChannel = Find(index, "mouthFrownLeft");
        _frownRightChannel = Find(index, "mouthFrownRight");
        _sneerLeftChannel = Find(index, "noseSneerLeft");
        _sneerRightChannel = Find(index, "noseSneerRight");
        _pressLeftChannel = Find(index, "mouthPressLeft");
        _pressRightChannel = Find(index, "mouthPressRight");
    }

    public void Write(ReadOnlySpan<float> channels, UnifiedExpressionShape[] shapes) =>
        Write(channels, shapes, VoiceEmotionState.Calm);

    public void Write(ReadOnlySpan<float> channels, UnifiedExpressionShape[] shapes, VoiceEmotionState emotion)
    {
        foreach ((int channel, int shape) in _direct)
        {
            shapes[shape].Weight = channels[channel];
        }

        foreach (int shape in ZeroedShapes)
        {
            shapes[shape].Weight = 0.0f;
        }

        if (emotion.ExpressiveStrength >= 0.002f)
        {
            ApplyEmotionTints(shapes, in emotion);
        }
    }

    public VoiceContext ExtractVoiceContext(ReadOnlySpan<float> channels) =>
        ExtractVoiceContext(channels, VoiceEmotionState.Calm);

    public VoiceContext ExtractVoiceContext(ReadOnlySpan<float> channels, VoiceEmotionState emotion)
    {
        float jaw = Math.Max(0.0f, channels[_jawOpenChannel] - 0.04f);
        float lowerDown = Math.Max(0.0f, ((channels[_mouthLowerDownLeftChannel] + channels[_mouthLowerDownRightChannel]) * 0.5f) - 0.04f);
        float upperUp = Math.Max(0.0f, ((channels[_mouthUpperUpLeftChannel] + channels[_mouthUpperUpRightChannel]) * 0.5f) - 0.04f);
        float funnel = Math.Max(0.0f, channels[_mouthFunnelChannel] - 0.05f);
        float speech = Math.Clamp(Math.Max(jaw * 1.25f, (jaw * 0.58f) + (lowerDown * 0.42f) + (funnel * 0.30f) + (upperUp * 0.24f)), 0.0f, 1.0f);

        float smileL = Math.Clamp((channels[_smileLeftChannel] * 0.78f) + (channels[_cheekSquintLeftChannel] * 0.38f), 0.0f, 1.0f);
        float smileR = Math.Clamp((channels[_smileRightChannel] * 0.78f) + (channels[_cheekSquintRightChannel] * 0.38f), 0.0f, 1.0f);

        float frown = Math.Max(0.0f, ((channels[_frownLeftChannel] + channels[_frownRightChannel]) * 0.5f) - 0.06f);
        float sneer = Math.Max(0.0f, ((channels[_sneerLeftChannel] + channels[_sneerRightChannel]) * 0.5f) - 0.08f);
        float press = Math.Max(0.0f, ((channels[_pressLeftChannel] + channels[_pressRightChannel]) * 0.5f) - 0.08f);
        float effort = Math.Clamp((frown * 0.85f) + (sneer * 0.70f) + (press * 0.45f), 0.0f, 1.0f);

        return new VoiceContext(speech, smileL, smileR, effort, emotion);
    }

    private static void ApplyEmotionTints(UnifiedExpressionShape[] shapes, in VoiceEmotionState emo)
    {
        float jawOpen = shapes[(int)UnifiedExpressions.JawOpen].Weight;
        float speechRoom = 1.0f - Math.Clamp(jawOpen * 0.50f, 0.0f, 0.50f);

        AddTint(shapes, UnifiedExpressions.CheekSquintLeft, (emo.Happy * 0.26f) + (emo.Disgust * 0.14f));
        AddTint(shapes, UnifiedExpressions.CheekSquintRight, (emo.Happy * 0.26f) + (emo.Disgust * 0.14f));
        AddTint(shapes, UnifiedExpressions.MouthCornerPullLeft, emo.Happy * 0.20f * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthCornerPullRight, ((emo.Happy * 0.20f) + (emo.Contempt * 0.18f)) * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthDimpleLeft, emo.Happy * 0.10f * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthDimpleRight, ((emo.Happy * 0.10f) + (emo.Contempt * 0.16f)) * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthFrownLeft, ((emo.Sad * 0.24f) + (emo.Fear * 0.10f) + (emo.Contempt * 0.08f)) * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthFrownRight, ((emo.Sad * 0.24f) + (emo.Fear * 0.10f)) * speechRoom);
        AddTint(shapes, UnifiedExpressions.NoseSneerLeft, (emo.Disgust * 0.34f) + (emo.Angry * 0.10f));
        AddTint(shapes, UnifiedExpressions.NoseSneerRight, (emo.Disgust * 0.34f) + (emo.Angry * 0.10f));
        AddTint(shapes, UnifiedExpressions.MouthUpperUpLeft, ((emo.Disgust * 0.18f) + (emo.Angry * 0.12f)) * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthUpperUpRight, ((emo.Disgust * 0.18f) + (emo.Angry * 0.12f)) * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthPressLeft, emo.Angry * 0.14f * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthPressRight, emo.Angry * 0.14f * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthStretchLeft, emo.Fear * 0.18f * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthStretchRight, emo.Fear * 0.18f * speechRoom);
        AddTint(shapes, UnifiedExpressions.MouthRaiserLower, ((emo.Sad * 0.14f) + (emo.Angry * 0.10f)) * speechRoom);
    }

    private static void AddTint(UnifiedExpressionShape[] shapes, UnifiedExpressions expression, float delta)
    {
        if (delta <= 0.001f)
        {
            return;
        }

        int slot = (int)expression;
        shapes[slot].Weight = Math.Clamp(shapes[slot].Weight + delta, 0.0f, 1.0f);
    }

    private static int Find(Dictionary<string, int> index, string channel) =>
        index.TryGetValue(channel, out int position)
            ? position
            : throw new InvalidDataException($"the model has no {channel} output");
}
