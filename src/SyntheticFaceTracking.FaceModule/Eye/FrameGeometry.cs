namespace SyntheticFaceTracking.FaceModule.Eye;

internal static class FrameGeometry
{
    public const int Width = 128;
    public const int Height = 72;
    public const int PixelCount = Width * Height;
    public const int RgbFloatCount = PixelCount * 3;
    public const int EyeGridStride = 4;
    public const int EyeGridWidth = Width / EyeGridStride;
    public const int EyeGridHeight = Height / EyeGridStride;

    public const int HalfWidth = Width / 2;
    public const int HalfHeight = Height / 2;
    public const int HalfPixelCount = HalfWidth * HalfHeight;

    public const int QuarterWidth = Width / 4;
    public const int QuarterHeight = Height / 4;
    public const int QuarterPixelCount = QuarterWidth * QuarterHeight;

    public const int CellSize = 8;
    public const int GridColumns = Width / CellSize;
    public const int GridRows = Height / CellSize;
    public const int CellCount = GridColumns * GridRows;
}
