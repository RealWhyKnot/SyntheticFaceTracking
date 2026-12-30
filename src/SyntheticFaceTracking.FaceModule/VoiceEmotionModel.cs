namespace SyntheticFaceTracking.FaceModule;

internal sealed class VoiceEmotionModel
{
    public const int EmotionCount = 8;
    public const int OutputCount = 9;
    private const string EmbeddedResourceName = "voice_emotion.sftm";

    private static readonly string[] ExpectedChannels =
    [
        "neutral",
        "happy",
        "angry",
        "sad",
        "contempt",
        "surprise",
        "fear",
        "disgust",
        "arousal",
    ];

    private VoiceEmotionModel(FaceModelMember[] members)
    {
        Members = members;
        Header = members[0].Header;
    }

    public ModelHeader Header { get; }

    public IReadOnlyList<FaceModelMember> Members { get; }

    public static VoiceEmotionModel Load(Stream stream)
    {
        FaceModelMember[] members = FaceModel.LoadMembers(stream);
        ModelHeader header = members[0].Header;
        return header.Outputs == OutputCount && header.Channels.SequenceEqual(ExpectedChannels, StringComparer.Ordinal)
            ? new VoiceEmotionModel(members)
            : throw new InvalidDataException("voice emotion model does not match expected 8-emotion + arousal layout");
    }

    public static VoiceEmotionModel? TryLoadEmbedded()
    {
        using Stream? stream = typeof(VoiceEmotionModel).Assembly.GetManifestResourceStream(EmbeddedResourceName);
        if (stream is null)
        {
            return null;
        }

        try
        {
            return Load(stream);
        }
        catch (InvalidDataException)
        {
            return null;
        }
    }
}
