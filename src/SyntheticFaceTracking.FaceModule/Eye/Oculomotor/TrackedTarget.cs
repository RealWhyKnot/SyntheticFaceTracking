using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

[StructLayout(LayoutKind.Auto)]
internal struct TrackedTarget
{
    public bool Active;
    public bool Confirmed;
    public bool IsFace;
    public float PositionX;
    public float PositionY;
    public float HeadY;
    public float Vx;
    public float Vy;
    public float Energy;
    public float Novelty;
    public float AreaFraction;
    public float FaceConfidence;
    public float EyeHalfSpanX;
    public float AgeSec;
    public float DwellSec;
    public float StaticHoldSec;
    public float InhibitionOfReturn;
    public int MissedFrames;
}
