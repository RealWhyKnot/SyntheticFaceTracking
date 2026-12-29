using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal sealed class FaceAnchorDetector
{
    public const int MaxFaces = 4;

    private const int Width = FrameGeometry.HalfWidth;
    private const int Height = FrameGeometry.HalfHeight;
    private const int Stride = Width + 1;
    private const float MinDarkEyeContrast = 11.0f;
    private const float MinBrightEyeContrast = 15.0f;

    private static readonly int[] HalfSeparations = [3, 5, 6, 8, 11];

    private readonly int[] _integral = new int[Stride * (Height + 1)];

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int Detect(ReadOnlySpan<byte> level1Luma, Span<FaceAnchor> output)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(level1Luma.Length, Width * Height, nameof(level1Luma));
        if (output.IsEmpty)
        {
            return 0;
        }

        BuildIntegralImage(level1Luma);

        int maxOut = Math.Min(output.Length, MaxFaces);
        int count = 0;

        for (int si = 0; si < HalfSeparations.Length; si++)
        {
            ScanScale(HalfSeparations[si], output, ref count, maxOut);
        }

        return count;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void BuildIntegralImage(ReadOnlySpan<byte> luma)
    {
        ref byte srcRef = ref MemoryMarshal.GetReference(luma);
        ref int satRef = ref MemoryMarshal.GetArrayDataReference(_integral);
        Array.Clear(_integral, 0, Stride);

        for (int pixelY = 0; pixelY < Height; pixelY++)
        {
            int srcRow = pixelY * Width;
            int prevRow = pixelY * Stride;
            int currRow = prevRow + Stride;
            Unsafe.Add(ref satRef, currRow) = 0;
            int rowSum = 0;

            for (int pixelX = 0; pixelX < Width; pixelX++)
            {
                rowSum += Unsafe.Add(ref srcRef, srcRow + pixelX);
                Unsafe.Add(ref satRef, currRow + pixelX + 1) = Unsafe.Add(ref satRef, prevRow + pixelX + 1) + rowSum;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ScanScale(int halfSep, Span<FaceAnchor> output, ref int count, int maxOut)
    {
        int eyeHalfW = Math.Max(1, halfSep / 2);
        int eyeHalfH = Math.Max(1, (halfSep + 1) / 3);
        int step = halfSep >= 8 ? 3 : 2;
        int vertOffset = eyeHalfH + Math.Max(1, halfSep / 2);

        int minX = halfSep + eyeHalfW + 1;
        int maxX = Width - minX - 1;
        int minY = Math.Max(3, vertOffset + eyeHalfH + 1);
        int maxY = Math.Min(Height - 4, Height - vertOffset - eyeHalfH - 1);

        if (minX > maxX || minY > maxY)
        {
            return;
        }

        float invEyeArea = 1.0f / (((2 * eyeHalfW) + 1) * ((2 * eyeHalfH) + 1));
        float invBrowArea = 1.0f / (((2 * halfSep) + 1) * ((2 * eyeHalfH) + 1));

        ref int satRef = ref MemoryMarshal.GetArrayDataReference(_integral);
        for (int cy = minY; cy <= maxY; cy += step)
        {
            for (int cx = minX; cx <= maxX; cx += step)
            {
                FaceAnchor candidate = EvaluateCandidate(ref satRef, cx, cy, halfSep, eyeHalfW, eyeHalfH, vertOffset, invEyeArea, invBrowArea);
                if (candidate.Confidence > 0.0f)
                {
                    FaceAnchor refined = RefinePeak(
                        ref satRef,
                        cx,
                        cy,
                        minX,
                        maxX,
                        minY,
                        maxY,
                        halfSep,
                        eyeHalfW,
                        eyeHalfH,
                        vertOffset,
                        invEyeArea,
                        invBrowArea,
                        candidate);
                    InsertNonMaxSuppressed(output, ref count, maxOut, refined);
                }
            }
        }
    }

    private static FaceAnchor RefinePeak(
        ref int satRef,
        int startX,
        int startY,
        int minX,
        int maxX,
        int minY,
        int maxY,
        int eyeOffset,
        int ew,
        int eh,
        int vertOffset,
        float invEyeArea,
        float invBrowArea,
        FaceAnchor initial)
    {
        int bestX = startX;
        int bestY = startY;
        FaceAnchor best = initial;

        int x0 = Math.Max(minX, startX - 1);
        int x1 = Math.Min(maxX, startX + 1);
        int y0 = Math.Max(minY, startY - 1);
        int y1 = Math.Min(maxY, startY + 1);
        for (int pixelY = y0; pixelY <= y1; pixelY++)
        {
            for (int pixelX = x0; pixelX <= x1; pixelX++)
            {
                if (pixelX == startX && pixelY == startY)
                {
                    continue;
                }

                FaceAnchor neighbor = EvaluateCandidate(ref satRef, pixelX, pixelY, eyeOffset, ew, eh, vertOffset, invEyeArea, invBrowArea);
                if (neighbor.Confidence > best.Confidence)
                {
                    best = neighbor;
                    bestX = pixelX;
                    bestY = pixelY;
                }
            }
        }

        float subX = bestX > minX && bestX < maxX
            ? SubpixelOffset(
                EvaluateCandidate(ref satRef, bestX - 1, bestY, eyeOffset, ew, eh, vertOffset, invEyeArea, invBrowArea).Confidence,
                best.Confidence,
                EvaluateCandidate(ref satRef, bestX + 1, bestY, eyeOffset, ew, eh, vertOffset, invEyeArea, invBrowArea).Confidence)
            : 0.0f;
        float subY = bestY > minY && bestY < maxY
            ? SubpixelOffset(
                EvaluateCandidate(ref satRef, bestX, bestY - 1, eyeOffset, ew, eh, vertOffset, invEyeArea, invBrowArea).Confidence,
                best.Confidence,
                EvaluateCandidate(ref satRef, bestX, bestY + 1, eyeOffset, ew, eh, vertOffset, invEyeArea, invBrowArea).Confidence)
            : 0.0f;

        float normX = ((bestX + subX + 0.5f) / Width * 2.0f) - 1.0f;
        float normY = 1.0f - ((bestY + subY + 0.5f) / Height * 2.0f);
        return best with
        {
            CenterX = Math.Clamp(normX, -1.0f, 1.0f),
            CenterY = Math.Clamp(normY, -1.0f, 1.0f),
        };
    }

    private static float SubpixelOffset(float before, float center, float after)
    {
        if (before <= 0.0f || after <= 0.0f)
        {
            return 0.0f;
        }

        float denom = (2.0f * center) - before - after;
        return denom > 1e-4f ? Math.Clamp(0.5f * (after - before) / denom, -0.5f, 0.5f) : 0.0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static FaceAnchor EvaluateCandidate(
        ref int satRef,
        int cx,
        int cy,
        int eyeOffset,
        int ew,
        int eh,
        int vertOffset,
        float invEyeArea,
        float invBrowArea)
    {
        float leftEye = BoxSum(ref satRef, cx - eyeOffset - ew, cy - eh, cx - eyeOffset + ew, cy + eh) * invEyeArea;
        float rightEye = BoxSum(ref satRef, cx + eyeOffset - ew, cy - eh, cx + eyeOffset + ew, cy + eh) * invEyeArea;
        float bridge = BoxSum(ref satRef, cx - ew, cy - eh, cx + ew, cy + eh) * invEyeArea;

        float minDarkBridge = Math.Min(bridge - leftEye, bridge - rightEye);
        float minBrightBridge = Math.Min(leftEye - bridge, rightEye - bridge);
        bool isBright = minBrightBridge > minDarkBridge;
        float bridgeContrast = isBright ? minBrightBridge : minDarkBridge;
        float minReq = isBright ? MinBrightEyeContrast : MinDarkEyeContrast;
        if (bridgeContrast < minReq || MathF.Abs(leftEye - rightEye) > bridgeContrast * 0.62f)
        {
            return default;
        }

        int cheekY = cy + vertOffset;
        int browY = cy - vertOffset;
        float leftCheek = BoxSum(ref satRef, cx - eyeOffset - ew, cheekY - eh, cx - eyeOffset + ew, cheekY + eh) * invEyeArea;
        float rightCheek = BoxSum(ref satRef, cx + eyeOffset - ew, cheekY - eh, cx + eyeOffset + ew, cheekY + eh) * invEyeArea;
        float cheekContrast = isBright
            ? Math.Min(leftEye - leftCheek, rightEye - rightCheek)
            : Math.Min(leftCheek - leftEye, rightCheek - rightEye);
        if (cheekContrast < minReq * 0.80f)
        {
            return default;
        }

        float forehead = BoxSum(ref satRef, cx - eyeOffset, browY - eh, cx + eyeOffset, browY + eh) * invBrowArea;
        float browContrast = isBright
            ? Math.Min(leftEye, rightEye) - forehead
            : forehead - Math.Max(leftEye, rightEye);
        if (browContrast < minReq * 0.35f)
        {
            return default;
        }

        float centerCheek = BoxSum(ref satRef, cx - ew, cheekY - eh, cx + ew, cheekY + eh) * invEyeArea;
        float centerCheekContrast = isBright
            ? Math.Min(leftEye, rightEye) - centerCheek
            : centerCheek - Math.Max(leftEye, rightEye);
        float minSkin = Math.Min(Math.Min(bridge, forehead), Math.Min(Math.Min(leftCheek, rightCheek), centerCheek));
        float maxSkin = Math.Max(Math.Max(bridge, forehead), Math.Max(Math.Max(leftCheek, rightCheek), centerCheek));
        float pairContrast = Math.Min(bridgeContrast, cheekContrast);
        return centerCheekContrast < minReq * 0.45f || (maxSkin - minSkin) > pairContrast * 0.78f
            ? default
            : ScoreValidatedCandidate(ref satRef, cx, cy, eyeOffset, ew, eh, invEyeArea, bridge, leftEye, rightEye, leftCheek, rightCheek, pairContrast, isBright);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static FaceAnchor ScoreValidatedCandidate(
        ref int satRef,
        int cx,
        int cy,
        int eyeOffset,
        int ew,
        int eh,
        float invEyeArea,
        float bridge,
        float leftEye,
        float rightEye,
        float leftCheek,
        float rightCheek,
        float pairContrast,
        bool isBright)
    {
        float cheekDiff = MathF.Abs(leftCheek - rightCheek);
        if (cheekDiff > pairContrast * 0.75f
            || IsPeriodicPattern(ref satRef, cx, cy, eyeOffset, ew, eh, invEyeArea, bridge, leftCheek, rightCheek, pairContrast, isBright))
        {
            return default;
        }

        float eyeSym = 1.0f - Math.Clamp(MathF.Abs(leftEye - rightEye) / Math.Max(1.0f, pairContrast), 0.0f, 1.0f);
        float cheekSym = 1.0f - Math.Clamp(cheekDiff / Math.Max(1.0f, pairContrast * 1.4f), 0.0f, 1.0f);
        float normX = ((cx + 0.5f) / Width * 2.0f) - 1.0f;
        float normY = 1.0f - ((cy + 0.5f) / Height * 2.0f);
        float dy = normY - 0.14f;
        float spatialPrior = 0.45f + (0.55f * MathF.Exp(-(normX * normX / 0.85f) - (dy * dy / 0.55f)));
        float scalePrior = eyeOffset is >= 5 and <= 8 ? 1.12f : 1.0f;
        float strength = Math.Clamp((pairContrast - 8.0f) / 36.0f, 0.0f, 1.5f);
        float confidence = strength * (0.45f + (0.35f * eyeSym) + (0.20f * cheekSym)) * spatialPrior * scalePrior;

        if (confidence < 0.24f)
        {
            return default;
        }

        float eyeHalfSpanX = (float)eyeOffset / Width * 2.0f;
        return new FaceAnchor(
            Math.Clamp(normX, -1.0f, 1.0f),
            Math.Clamp(normY, -1.0f, 1.0f),
            eyeHalfSpanX,
            confidence,
            isBright);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsPeriodicPattern(
        ref int satRef,
        int cx,
        int cy,
        int eyeOffset,
        int ew,
        int eh,
        float invEyeArea,
        float bridge,
        float leftCheek,
        float rightCheek,
        float pairContrast,
        bool isBright)
    {
        int x3L = cx - (3 * eyeOffset);
        int x3R = cx + (3 * eyeOffset);
        bool hasLeft = x3L - ew >= 0;
        bool hasRight = x3R + ew < Width;
        bool leftPeriodic = false;
        if (hasLeft)
        {
            float mid2L = BoxSum(ref satRef, cx - (2 * eyeOffset) - ew, cy - eh, cx - (2 * eyeOffset) + ew, cy + eh) * invEyeArea;
            float farL = BoxSum(ref satRef, x3L - ew, cy - eh, x3L + ew, cy + eh) * invEyeArea;
            float farCL = isBright ? farL - mid2L : mid2L - farL;
            leftPeriodic = MathF.Abs(mid2L - bridge) <= pairContrast * 0.45f && farCL > pairContrast * 0.50f;
        }

        bool rightPeriodic = false;
        if (hasRight)
        {
            float mid2R = BoxSum(ref satRef, cx + (2 * eyeOffset) - ew, cy - eh, cx + (2 * eyeOffset) + ew, cy + eh) * invEyeArea;
            float farR = BoxSum(ref satRef, x3R - ew, cy - eh, x3R + ew, cy + eh) * invEyeArea;
            float farCR = isBright ? farR - mid2R : mid2R - farR;
            rightPeriodic = MathF.Abs(mid2R - bridge) <= pairContrast * 0.45f && farCR > pairContrast * 0.50f;
        }

        if ((hasLeft && hasRight && leftPeriodic && rightPeriodic)
            || (!hasRight && leftPeriodic)
            || (!hasLeft && rightPeriodic))
        {
            return true;
        }

        int vertStep = eh + Math.Max(1, eyeOffset / 2);
        int lowerY = cy + (2 * vertStep);
        if (lowerY + eh < Height)
        {
            float lowL = BoxSum(ref satRef, cx - eyeOffset - ew, lowerY - eh, cx - eyeOffset + ew, lowerY + eh) * invEyeArea;
            float lowR = BoxSum(ref satRef, cx + eyeOffset - ew, lowerY - eh, cx + eyeOffset + ew, lowerY + eh) * invEyeArea;
            float lowC = isBright
                ? Math.Min(lowL - leftCheek, lowR - rightCheek)
                : Math.Min(leftCheek - lowL, rightCheek - lowR);
            if (lowC > pairContrast * 0.55f)
            {
                return true;
            }
        }

        int upperY = cy - (2 * vertStep);
        if (upperY - eh >= 0)
        {
            float highL = BoxSum(ref satRef, cx - eyeOffset - ew, upperY - eh, cx - eyeOffset + ew, upperY + eh) * invEyeArea;
            float highR = BoxSum(ref satRef, cx + eyeOffset - ew, upperY - eh, cx + eyeOffset + ew, upperY + eh) * invEyeArea;
            float highC = isBright
                ? Math.Min(highL - bridge, highR - bridge)
                : Math.Min(bridge - highL, bridge - highR);
            if (highC > pairContrast * 0.55f)
            {
                return true;
            }
        }

        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BoxSum(ref int satRef, int x0, int y0, int x1, int y1)
    {
        int rx1 = x1 + 1;
        int r0 = y0 * Stride;
        int r1 = (y1 + 1) * Stride;
        return Unsafe.Add(ref satRef, r1 + rx1)
            - Unsafe.Add(ref satRef, r0 + rx1)
            - Unsafe.Add(ref satRef, r1 + x0)
            + Unsafe.Add(ref satRef, r0 + x0);
    }

    private static void InsertNonMaxSuppressed(Span<FaceAnchor> output, ref int count, int maxOut, FaceAnchor candidate)
    {
        for (int anchorIndex = 0; anchorIndex < count; anchorIndex++)
        {
            float mergeRadius = Math.Max(0.24f, Math.Max(output[anchorIndex].EyeHalfSpanX, candidate.EyeHalfSpanX) * 2.6f);
            float dx = output[anchorIndex].CenterX - candidate.CenterX;
            float dy = output[anchorIndex].CenterY - candidate.CenterY;
            if ((dx * dx) + (dy * dy) < mergeRadius * mergeRadius)
            {
                if (candidate.Confidence > output[anchorIndex].Confidence)
                {
                    output[anchorIndex] = candidate;
                    SortDescending(output, count);
                }

                return;
            }
        }

        int insertAt = count;
        while (insertAt > 0 && output[insertAt - 1].Confidence < candidate.Confidence)
        {
            if (insertAt < maxOut)
            {
                output[insertAt] = output[insertAt - 1];
            }

            insertAt--;
        }

        if (insertAt < maxOut)
        {
            output[insertAt] = candidate;
            if (count < maxOut)
            {
                count++;
            }
        }
    }

    private static void SortDescending(Span<FaceAnchor> items, int count)
    {
        for (int anchorIndex = 1; anchorIndex < count; anchorIndex++)
        {
            FaceAnchor cur = items[anchorIndex];
            int previousIndex = anchorIndex - 1;
            while (previousIndex >= 0 && items[previousIndex].Confidence < cur.Confidence)
            {
                items[previousIndex + 1] = items[previousIndex];
                previousIndex--;
            }

            items[previousIndex + 1] = cur;
        }
    }
}
