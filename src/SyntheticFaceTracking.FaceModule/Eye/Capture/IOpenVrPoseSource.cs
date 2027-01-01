namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal interface IOpenVrPoseSource : IDisposable
{
    OpenVrPose Sample(int windowWidth, int windowHeight);

    bool TryOpenVrView() => false;
}
