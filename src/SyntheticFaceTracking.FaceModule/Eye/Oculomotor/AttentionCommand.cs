using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct AttentionCommand(
    float TargetX,
    float TargetY,
    float VelocityX,
    float VelocityY,
    float StabilizationX,
    float StabilizationY,
    float Convergence,
    float Arousal,
    float FoveatedLuminance,
    bool IsTrackingActive,
    bool IsResting,
    bool IsMenuMode,
    bool SceneCutOccurred,
    bool IsFaceAnchor = false,
    float FaceEyeHalfSpanX = 0.0f)
{
    public static AttentionCommand Resting { get; } = new(
        TargetX: 0.0f,
        TargetY: 0.0f,
        VelocityX: 0.0f,
        VelocityY: 0.0f,
        StabilizationX: 0.0f,
        StabilizationY: 0.0f,
        Convergence: 0.0f,
        Arousal: 0.0f,
        FoveatedLuminance: 0.45f,
        IsTrackingActive: false,
        IsResting: true,
        IsMenuMode: false,
        SceneCutOccurred: false);
}
