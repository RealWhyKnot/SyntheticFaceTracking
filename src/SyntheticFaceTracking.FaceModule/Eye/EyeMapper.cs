using SyntheticFaceTracking.FaceModule.Eye.Oculomotor;
using VRCFaceTracking.Core.Params.Data;
using VRCFaceTracking.Core.Params.Expressions;
using VRCFaceTracking.Core.Types;

namespace SyntheticFaceTracking.FaceModule.Eye;

internal static class EyeMapper
{
    public const float MinPupilMm = 2.0f;
    public const float MaxPupilMm = 8.0f;

    public static void Write(in EyePose pose, UnifiedEyeData eye, UnifiedExpressionShape[] shapes)
    {
        eye.Left.Gaze = new Vector2(pose.LeftGazeX, pose.LeftGazeY);
        eye.Right.Gaze = new Vector2(pose.RightGazeX, pose.RightGazeY);
        eye.Left.Openness = pose.LeftOpenness;
        eye.Right.Openness = pose.RightOpenness;
        eye.Left.PupilDiameter_MM = pose.PupilDiameterMm;
        eye.Right.PupilDiameter_MM = pose.PupilDiameterMm;
        eye._minDilation = MinPupilMm;
        eye._maxDilation = MaxPupilMm;

        shapes[(int)UnifiedExpressions.EyeWideLeft].Weight = pose.EyeWideLeft;
        shapes[(int)UnifiedExpressions.EyeWideRight].Weight = pose.EyeWideRight;
        shapes[(int)UnifiedExpressions.EyeSquintLeft].Weight = pose.EyeSquintLeft;
        shapes[(int)UnifiedExpressions.EyeSquintRight].Weight = pose.EyeSquintRight;
        shapes[(int)UnifiedExpressions.BrowInnerUpLeft].Weight = pose.BrowInnerUpLeft;
        shapes[(int)UnifiedExpressions.BrowInnerUpRight].Weight = pose.BrowInnerUpRight;
        shapes[(int)UnifiedExpressions.BrowOuterUpLeft].Weight = pose.BrowOuterUpLeft;
        shapes[(int)UnifiedExpressions.BrowOuterUpRight].Weight = pose.BrowOuterUpRight;
        shapes[(int)UnifiedExpressions.BrowLowererLeft].Weight = pose.BrowLowererLeft;
        shapes[(int)UnifiedExpressions.BrowLowererRight].Weight = pose.BrowLowererRight;
        shapes[(int)UnifiedExpressions.BrowPinchLeft].Weight = pose.BrowPinchLeft;
        shapes[(int)UnifiedExpressions.BrowPinchRight].Weight = pose.BrowPinchRight;
    }
}
