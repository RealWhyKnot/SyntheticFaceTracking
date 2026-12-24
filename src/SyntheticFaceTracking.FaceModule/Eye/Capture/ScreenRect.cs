using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

[StructLayout(LayoutKind.Sequential)]
internal readonly record struct ScreenRect(int Left, int Top, int Right, int Bottom)
{
    public int Width => Right - Left;

    public int Height => Bottom - Top;

    public bool IsEmpty => Right <= Left || Bottom <= Top;

    public bool Contains(int pixelX, int pixelY) => pixelX >= Left && pixelX < Right && pixelY >= Top && pixelY < Bottom;

    public ScreenRect Intersect(ScreenRect other)
    {
        int left = Math.Max(Left, other.Left);
        int top = Math.Max(Top, other.Top);
        int right = Math.Min(Right, other.Right);
        int bottom = Math.Min(Bottom, other.Bottom);
        return right > left && bottom > top ? new ScreenRect(left, top, right, bottom) : default;
    }

    public ScreenRect Offset(int dx, int dy) => new(Left + dx, Top + dy, Right + dx, Bottom + dy);
}
