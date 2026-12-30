using System.Runtime.CompilerServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal sealed class MotionSaliencyAnalyzer
{
    public const int MaxClusters = 6;

    private const float BaseNoiseFloor = 8.5f;
    private const float EgoGradientMargin = 0.16f;
    private const float HabituationTauSec = 2.4f;
    private const float HabituationDamping = 0.24f;
    private const float CellActiveThreshold = 5.0f;
    private const float MinSingleCellEnergy = 16.0f;
    private const float GlobalShimmerStart = 0.44f;
    private const float GlobalShimmerFull = 0.78f;

    private readonly float[] _spatialPrior = BuildVrChatPrior();
    private readonly int[] _rawMotionInt = new int[FrameGeometry.CellCount];
    private readonly int[] _gradInt = new int[FrameGeometry.CellCount];
    private readonly int[] _lumaInt = new int[FrameGeometry.CellCount];
    private readonly float[] _rawMotion = new float[FrameGeometry.CellCount];
    private readonly float[] _saliency = new float[FrameGeometry.CellCount];
    private readonly float[] _novelty = new float[FrameGeometry.CellCount];
    private readonly float[] _habituation = new float[FrameGeometry.CellCount];
    private readonly float[] _gradientGrid = new float[FrameGeometry.CellCount];

    public void Reset()
    {
        Array.Clear(_habituation);
        Array.Clear(_saliency);
        Array.Clear(_novelty);
    }

    public VisionFrameResult Analyze(
        ReadOnlySpan<byte> previous,
        ReadOnlySpan<byte> current,
        EgoMotionEstimate ego,
        float deltaSeconds,
        float gazeNormX,
        float gazeNormY,
        bool isStereoMirror,
        Span<SalientCluster> clusterBuffer)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(previous.Length, FrameGeometry.PixelCount, nameof(previous));
        ArgumentOutOfRangeException.ThrowIfNotEqual(current.Length, FrameGeometry.PixelCount, nameof(current));

        (float sceneLuma, float foveaLuma) = ComputeResidualsAndGradients(previous, current, ego, gazeNormX, gazeNormY);

        if (ego.IsSceneCut)
        {
            DecayHabituation(0.45f);
            (float cutIdleX, float cutIdleY, float cutIdleStr) = ExtractStaticHorizonInterest(gazeNormX, gazeNormY);
            return new VisionFrameResult(ego, 0, foveaLuma, sceneLuma, 1.0f, cutIdleX, cutIdleY, cutIdleStr, isStereoMirror);
        }

        float activeFraction = UpdateHabituationAndSaliency(deltaSeconds);
        int clusterCount = ExtractClusters(clusterBuffer);
        (float idleX, float idleY, float idleStr) = ExtractStaticHorizonInterest(gazeNormX, gazeNormY);

        return new VisionFrameResult(ego, clusterCount, foveaLuma, sceneLuma, activeFraction, idleX, idleY, idleStr, isStereoMirror);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private (float SceneLuma, float FoveaLuma) ComputeResidualsAndGradients(
        ReadOnlySpan<byte> previous,
        ReadOnlySpan<byte> current,
        EgoMotionEstimate ego,
        float gazeNormX,
        float gazeNormY)
    {
        float egoSpeed = MathF.Sqrt((ego.ShiftX * ego.ShiftX) + (ego.ShiftY * ego.ShiftY))
            + (MathF.Abs(ego.RadialZoom) * 40.0f)
            + (MathF.Abs(ego.Roll) * 48.0f);
        float gradFactor = Math.Clamp(EgoGradientMargin * (0.35f + (egoSpeed * 0.28f)), 0.04f, 0.65f);
        float noiseFloor = BaseNoiseFloor + (egoSpeed * 0.65f);
        int noiseInt = (int)MathF.Round(noiseFloor);
        int gradQ8 = (int)MathF.Round(gradFactor * 256.0f);

        ResidualGridAccumulator.Accumulate(previous, current, ego, noiseInt, gradQ8, _rawMotionInt, _gradInt, _lumaInt);
        return FinalizeCellGrids(gazeNormX, gazeNormY);
    }

    private (float SceneLuma, float FoveaLuma) FinalizeCellGrids(float gazeNormX, float gazeNormY)
    {
        const float InvCellPixels = 1.0f / (FrameGeometry.CellSize * FrameGeometry.CellSize);
        float gazeCol = (gazeNormX + 1.0f) * 0.5f * (FrameGeometry.GridColumns - 1);
        float gazeRow = (1.0f - gazeNormY) * 0.5f * (FrameGeometry.GridRows - 1);

        double totalLuma = 0.0;
        double foveaLuma = 0.0;
        double foveaWeight = 0.0;

        for (int row = 0; row < FrameGeometry.GridRows; row++)
        {
            float dy = row - gazeRow;
            int rowBase = row * FrameGeometry.GridColumns;
            for (int col = 0; col < FrameGeometry.GridColumns; col++)
            {
                int cellIndex = rowBase + col;
                _rawMotion[cellIndex] = _rawMotionInt[cellIndex] * InvCellPixels;
                _gradientGrid[cellIndex] = _gradInt[cellIndex] * InvCellPixels;
                float cellLuma = _lumaInt[cellIndex] * InvCellPixels;
                totalLuma += cellLuma;

                float dx = col - gazeCol;
                float distSq = (dx * dx) + (dy * dy);
                if (distSq < 9.0f)
                {
                    float gazeWeight = 1.0f / (1.0f + (distSq * 0.55f));
                    foveaLuma += cellLuma * gazeWeight;
                    foveaWeight += gazeWeight;
                }
            }
        }

        float scene = (float)(totalLuma / (FrameGeometry.CellCount * 255.0));
        float fovea = foveaWeight > 0.0 ? (float)(foveaLuma / (foveaWeight * 255.0)) : scene;
        return (Math.Clamp(scene, 0.0f, 1.0f), Math.Clamp(fovea, 0.0f, 1.0f));
    }

    private float UpdateHabituationAndSaliency(float deltaSeconds)
    {
        float dt = Math.Clamp(deltaSeconds, 0.01f, 0.5f);
        float alpha = 1.0f - MathF.Exp(-dt / HabituationTauSec);
        int activeCount = 0;

        for (int cellIndex = 0; cellIndex < FrameGeometry.CellCount; cellIndex++)
        {
            float raw = _rawMotion[cellIndex];
            float hab = _habituation[cellIndex];
            if (raw >= CellActiveThreshold)
            {
                activeCount++;
            }

            float nov = raw / (hab + 3.5f);
            float noveltyBoost = nov > 2.0f ? 1.0f + Math.Min(1.2f, (nov - 2.0f) * 0.35f) : 1.0f;
            float damped = raw * _spatialPrior[cellIndex] * noveltyBoost / (1.0f + (HabituationDamping * hab));

            _saliency[cellIndex] = damped;
            _novelty[cellIndex] = nov;
            _habituation[cellIndex] = hab + ((raw - hab) * alpha);
        }

        float activeFraction = (float)activeCount / FrameGeometry.CellCount;
        if (activeFraction > GlobalShimmerStart)
        {
            float shimmerRatio = Math.Clamp((activeFraction - GlobalShimmerStart) / (GlobalShimmerFull - GlobalShimmerStart), 0.0f, 1.0f);
            float shimmerGain = 1.0f - (shimmerRatio * shimmerRatio * (3.0f - (2.0f * shimmerRatio)) * 0.85f);
            for (int cellIndex = 0; cellIndex < FrameGeometry.CellCount; cellIndex++)
            {
                _saliency[cellIndex] *= shimmerGain;
            }
        }

        return activeFraction;
    }

    private int ExtractClusters(Span<SalientCluster> output)
    {
        if (output.IsEmpty)
        {
            return 0;
        }

        int maxOut = Math.Min(output.Length, MaxClusters);
        Span<byte> visited = stackalloc byte[FrameGeometry.CellCount];
        Span<int> queue = stackalloc int[FrameGeometry.CellCount];
        int count = 0;

        for (int start = 0; start < FrameGeometry.CellCount; start++)
        {
            if (visited[start] != 0 || _saliency[start] < CellActiveThreshold)
            {
                continue;
            }

            SalientCluster cluster = FloodFillCluster(start, visited, queue);
            if (cluster.Energy <= 0.0f
                || (cluster.AreaFraction <= 1.5f / FrameGeometry.CellCount && cluster.Energy < MinSingleCellEnergy))
            {
                continue;
            }

            InsertSorted(output, ref count, maxOut, cluster);
        }

        return count;
    }

    private SalientCluster FloodFillCluster(int startCell, Span<byte> visited, Span<int> queue)
    {
        int head = 0;
        int tail = 0;
        visited[startCell] = 1;
        queue[tail++] = startCell;

        float totalEnergy = 0.0f;
        float sumX = 0.0f;
        float sumY = 0.0f;
        float maxNovelty = 0.0f;
        int minCol = FrameGeometry.GridColumns;
        int maxCol = 0;
        int minRow = FrameGeometry.GridRows;
        int maxRow = 0;
        int cellCount = 0;

        while (head < tail)
        {
            int cell = queue[head++];
            int row = cell / FrameGeometry.GridColumns;
            int col = cell % FrameGeometry.GridColumns;
            float sal = _saliency[cell];

            totalEnergy += sal;
            sumX += (col + 0.5f) * sal;
            sumY += (row + 0.5f) * sal;
            if (_novelty[cell] > maxNovelty)
            {
                maxNovelty = _novelty[cell];
            }

            minCol = Math.Min(minCol, col);
            maxCol = Math.Max(maxCol, col);
            minRow = Math.Min(minRow, row);
            maxRow = Math.Max(maxRow, row);
            cellCount++;

            TryEnqueue(col - 1, row, visited, queue, ref tail);
            TryEnqueue(col + 1, row, visited, queue, ref tail);
            TryEnqueue(col, row - 1, visited, queue, ref tail);
            TryEnqueue(col, row + 1, visited, queue, ref tail);
        }

        return totalEnergy <= 0.0f
            ? default
            : BuildClusterSummary(totalEnergy, sumX, sumY, maxNovelty, minCol, maxCol, minRow, maxRow, cellCount);
    }

    private static SalientCluster BuildClusterSummary(
        float totalEnergy,
        float sumX,
        float sumY,
        float maxNovelty,
        int minCol,
        int maxCol,
        int minRow,
        int maxRow,
        int cellCount)
    {
        float meanCol = sumX / totalEnergy;
        float meanRow = sumY / totalEnergy;
        int boxCols = maxCol - minCol + 1;
        int boxRows = maxRow - minRow + 1;

        float centerX = (meanCol / FrameGeometry.GridColumns * 2.0f) - 1.0f;
        float centerY = 1.0f - (meanRow / FrameGeometry.GridRows * 2.0f);

        float headRow = meanRow;
        if (boxRows >= 2 && boxRows >= boxCols * 0.85f && minRow >= 1)
        {
            float uprightness = Math.Clamp((boxRows / (float)Math.Max(1, boxCols)) - 0.5f, 0.0f, 1.0f);
            float upperThirdRow = minRow + (boxRows * 0.28f);
            headRow = meanRow + ((upperThirdRow - meanRow) * (0.45f + (0.35f * uprightness)));
        }

        float headBiasY = 1.0f - (headRow / FrameGeometry.GridRows * 2.0f);
        float areaFraction = (float)cellCount / FrameGeometry.CellCount;
        float boxW = (float)boxCols / FrameGeometry.GridColumns;
        float boxH = (float)boxRows / FrameGeometry.GridRows;

        return new SalientCluster(
            Math.Clamp(centerX, -1.0f, 1.0f),
            Math.Clamp(centerY, -1.0f, 1.0f),
            Math.Clamp(headBiasY, -1.0f, 1.0f),
            totalEnergy,
            maxNovelty,
            areaFraction,
            boxW,
            boxH);
    }

    private void TryEnqueue(int col, int row, Span<byte> visited, Span<int> queue, ref int tail)
    {
        if ((uint)col >= FrameGeometry.GridColumns || (uint)row >= FrameGeometry.GridRows)
        {
            return;
        }

        int idx = (row * FrameGeometry.GridColumns) + col;
        if (visited[idx] == 0 && _saliency[idx] >= CellActiveThreshold * 0.72f)
        {
            visited[idx] = 1;
            queue[tail++] = idx;
        }
    }

    private static void InsertSorted(Span<SalientCluster> output, ref int count, int maxOut, SalientCluster cluster)
    {
        int insertAt = count;
        while (insertAt > 0 && output[insertAt - 1].Energy < cluster.Energy)
        {
            if (insertAt < maxOut)
            {
                output[insertAt] = output[insertAt - 1];
            }

            insertAt--;
        }

        if (insertAt < maxOut)
        {
            output[insertAt] = cluster;
            if (count < maxOut)
            {
                count++;
            }
        }
    }

    private (float X, float Y, float Strength) ExtractStaticHorizonInterest(float gazeNormX, float gazeNormY)
    {
        float bestScore = 0.0f;
        float bestX = 0.0f;
        float bestY = -0.03f;

        for (int row = 1; row < FrameGeometry.GridRows - 2; row++)
        {
            float ny = 1.0f - ((row + 0.5f) / FrameGeometry.GridRows * 2.0f);
            for (int col = 2; col < FrameGeometry.GridColumns - 2; col++)
            {
                float nx = ((col + 0.5f) / FrameGeometry.GridColumns * 2.0f) - 1.0f;
                int cell = (row * FrameGeometry.GridColumns) + col;
                float grad = _gradientGrid[cell];
                if (grad < 4.0f)
                {
                    continue;
                }

                float dx = nx - gazeNormX;
                float dy = ny - gazeNormY;
                float noveltyDist = ((dx * dx) + (dy * dy)) < 0.04f ? 0.35f : 1.0f;
                float score = grad * _spatialPrior[cell] * noveltyDist;
                if (score > bestScore)
                {
                    bestScore = score;
                    bestX = nx;
                    bestY = ny;
                }
            }
        }

        float strength = Math.Clamp(bestScore / 28.0f, 0.0f, 1.0f);
        return (bestX, bestY, strength);
    }

    private void DecayHabituation(float factor)
    {
        for (int cellIndex = 0; cellIndex < FrameGeometry.CellCount; cellIndex++)
        {
            _habituation[cellIndex] *= factor;
        }
    }

    private static float[] BuildVrChatPrior()
    {
        float[] prior = new float[FrameGeometry.CellCount];
        for (int row = 0; row < FrameGeometry.GridRows; row++)
        {
            float ny = 1.0f - ((row + 0.5f) / FrameGeometry.GridRows * 2.0f);
            for (int col = 0; col < FrameGeometry.GridColumns; col++)
            {
                float nx = ((col + 0.5f) / FrameGeometry.GridColumns * 2.0f) - 1.0f;
                float socialY = ny - 0.02f;
                float gaussian = MathF.Exp(-(nx * nx / 0.58f) - (socialY * socialY / 0.44f));
                float weight = 0.22f + (0.78f * gaussian);

                if (col <= 2 && row >= FrameGeometry.GridRows - 2)
                {
                    weight *= 0.10f;
                }
                else if (row == 0 && (col <= 2 || col >= FrameGeometry.GridColumns - 3))
                {
                    weight *= 0.22f;
                }
                else if (row >= FrameGeometry.GridRows - 2)
                {
                    weight *= 0.28f;
                }
                else if (col is 0 or FrameGeometry.GridColumns - 1)
                {
                    weight *= 0.45f;
                }

                prior[(row * FrameGeometry.GridColumns) + col] = weight;
            }
        }

        return prior;
    }
}
