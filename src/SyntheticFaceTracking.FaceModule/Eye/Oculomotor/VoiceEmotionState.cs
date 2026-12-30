using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct VoiceEmotionState(
    float Neutral,
    float Happy,
    float Angry,
    float Sad,
    float Contempt,
    float Surprise,
    float Fear,
    float Disgust,
    float Arousal)
{
    public static VoiceEmotionState Calm { get; } = new(
        Neutral: 1.0f,
        Happy: 0.0f,
        Angry: 0.0f,
        Sad: 0.0f,
        Contempt: 0.0f,
        Surprise: 0.0f,
        Fear: 0.0f,
        Disgust: 0.0f,
        Arousal: 0.0f);

    public float ExpressiveStrength =>
        Math.Clamp(
            Math.Max(
                Math.Max(Math.Max(Happy, Angry), Math.Max(Sad, Contempt)),
                Math.Max(Math.Max(Surprise, Fear), Disgust)),
            0.0f,
            1.0f);
}
