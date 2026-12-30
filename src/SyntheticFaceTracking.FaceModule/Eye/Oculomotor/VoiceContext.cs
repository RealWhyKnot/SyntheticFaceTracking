using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct VoiceContext(
    float SpeechEnergy,
    float SmileLeft,
    float SmileRight,
    float Effort = 0.0f,
    VoiceEmotionState Emotion = default);
