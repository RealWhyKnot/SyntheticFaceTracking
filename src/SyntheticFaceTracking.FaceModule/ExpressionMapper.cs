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

    public void Write(ReadOnlySpan<float> channels, UnifiedExpressionShape[] shapes)
    {
        foreach ((int channel, int shape) in _direct)
        {
            shapes[shape].Weight = channels[channel];
        }

        foreach (int shape in ZeroedShapes)
        {
            shapes[shape].Weight = 0.0f;
        }
    }

    public VoiceContext ExtractVoiceContext(ReadOnlySpan<float> channels)
    {
        float jaw = channels[_jawOpenChannel];
        float lowerDown = (channels[_mouthLowerDownLeftChannel] + channels[_mouthLowerDownRightChannel]) * 0.5f;
        float upperUp = (channels[_mouthUpperUpLeftChannel] + channels[_mouthUpperUpRightChannel]) * 0.5f;
        float funnel = channels[_mouthFunnelChannel];
        float speech = Math.Clamp(Math.Max(jaw * 1.25f, (jaw * 0.55f) + (lowerDown * 0.42f) + (funnel * 0.36f) + (upperUp * 0.28f)), 0.0f, 1.0f);

        float smileL = Math.Clamp((channels[_smileLeftChannel] * 0.78f) + (channels[_cheekSquintLeftChannel] * 0.42f), 0.0f, 1.0f);
        float smileR = Math.Clamp((channels[_smileRightChannel] * 0.78f) + (channels[_cheekSquintRightChannel] * 0.42f), 0.0f, 1.0f);

        float frown = (channels[_frownLeftChannel] + channels[_frownRightChannel]) * 0.5f;
        float sneer = (channels[_sneerLeftChannel] + channels[_sneerRightChannel]) * 0.5f;
        float press = (channels[_pressLeftChannel] + channels[_pressRightChannel]) * 0.5f;
        float effort = Math.Clamp((frown * 0.90f) + (sneer * 0.85f) + (press * 0.55f), 0.0f, 1.0f);

        return new VoiceContext(speech, smileL, smileR, effort);
    }

    private static int Find(Dictionary<string, int> index, string channel) =>
        index.TryGetValue(channel, out int position)
            ? position
            : throw new InvalidDataException($"the model has no {channel} output");
}
