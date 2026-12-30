using SyntheticFaceTracking.FaceModule.Eye.Vision;

namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

internal sealed class TargetTrackTable
{
    public const int MaxTracks = 8;

    private const float MotionMatchRadius = 0.34f;
    private const float FaceMatchRadius = 0.28f;
    private const float MotionConfirmAgeSec = 0.24f;
    private const float FaceConfirmAgeSec = 0.14f;
    private const float MotionMaxMissedSec = 0.22f;
    private const float FaceMaxMissedSec = 0.42f;
    private const float FaceMissedDecayTauSec = 0.475f;
    private const float MotionMissedDecayTauSec = 0.14f;
    private const float MinFaceLockDwellSec = 1.25f;
    private const float MinMotionLockDwellSec = 0.55f;
    private const float MinMotionScoreIdle = 18.0f;
    private const float MinMotionScoreWithFace = 38.0f;
    private const float MotionIorDecayTauSec = 7.5f;
    private const float FaceIorDecayTauSec = 5.0f;

    private readonly TrackedTarget[] _tracks = new TrackedTarget[MaxTracks];

    public ref TrackedTarget this[int index] => ref _tracks[index];

    public void Clear() => Array.Clear(_tracks);

    public float Update(
        ReadOnlySpan<FaceAnchor> faces,
        ReadOnlySpan<SalientCluster> clusters,
        ref int lockedSlot,
        float dt) =>
        Update(faces, clusters, default, ref lockedSlot, dt);

    public float Update(
        ReadOnlySpan<FaceAnchor> faces,
        ReadOnlySpan<SalientCluster> clusters,
        EgoMotionEstimate ego,
        ref int lockedSlot,
        float dt)
    {
        WarpForEgoMotion(ego);
        Span<bool> matched = stackalloc bool[MaxTracks];
        float arousalDelta = 0.0f;

        MatchFaces(faces, matched, dt);
        arousalDelta += MatchMotionClusters(clusters, matched, dt);
        UpdateUnmatched(matched, ref lockedSlot, dt);
        return arousalDelta;
    }

    private void WarpForEgoMotion(EgoMotionEstimate ego)
    {
        if (ego.IsSceneCut
            || !float.IsFinite(ego.Confidence)
            || ego.Confidence < 0.30f
            || !float.IsFinite(ego.ShiftX)
            || !float.IsFinite(ego.ShiftY))
        {
            return;
        }

        float deltaNormX = Math.Clamp(ego.ShiftX / (FrameGeometry.Width * 0.5f), -2.0f, 2.0f);
        float deltaNormY = Math.Clamp(-ego.ShiftY / (FrameGeometry.Height * 0.5f), -2.0f, 2.0f);
        if (MathF.Abs(deltaNormX) < 0.002f && MathF.Abs(deltaNormY) < 0.002f)
        {
            return;
        }

        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            ref TrackedTarget target = ref _tracks[trackIndex];
            if (!target.Active)
            {
                continue;
            }

            target.PositionX = Math.Clamp(target.PositionX + deltaNormX, -1.0f, 1.0f);
            target.PositionY = Math.Clamp(target.PositionY + deltaNormY, -1.0f, 1.0f);
            target.HeadY = Math.Clamp(target.HeadY + deltaNormY, -1.0f, 1.0f);
        }
    }

    public void AgeWithoutDetections(ref int lockedSlot, float dt)
    {
        float motionDecay = MathF.Exp(-dt / MotionIorDecayTauSec);
        float faceDecay = MathF.Exp(-dt / FaceIorDecayTauSec);
        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            ref TrackedTarget target = ref _tracks[trackIndex];
            if (!target.Active)
            {
                continue;
            }

            if (target.IsFace)
            {
                target.StaticHoldSec += dt;
                target.FaceConfidence *= MathF.Exp(-dt / 1.4f);
            }
            else
            {
                target.Energy *= MathF.Exp(-dt / 0.32f);
            }

            if (trackIndex != lockedSlot)
            {
                target.InhibitionOfReturn *= target.IsFace ? faceDecay : motionDecay;
            }
            else
            {
                target.DwellSec += dt;
            }

            bool expired = target.IsFace ? target.FaceConfidence < 0.10f : target.Energy < 1.8f;
            if (expired)
            {
                target.Active = false;
                if (lockedSlot == trackIndex)
                {
                    lockedSlot = -1;
                }
            }
        }
    }

    public void AdvanceLockedDwell(int lockedSlot, float preferredDwellSec, float dt)
    {
        if (lockedSlot < 0 || !_tracks[lockedSlot].Active)
        {
            return;
        }

        ref TrackedTarget locked = ref _tracks[lockedSlot];
        locked.DwellSec += dt;
        if (locked.DwellSec <= preferredDwellSec)
        {
            return;
        }

        if (locked.IsFace)
        {
            if (CountOtherConfirmedTargets(lockedSlot) > 0)
            {
                locked.InhibitionOfReturn = Math.Min(2.4f, locked.InhibitionOfReturn + (dt * 0.34f));
            }
        }
        else
        {
            locked.InhibitionOfReturn = Math.Min(4.5f, locked.InhibitionOfReturn + (dt * 0.95f));
        }
    }

    public int PickBestSlot(int lockedSlot, float preferredDwellSec)
    {
        bool hasFace = HasConfirmedFace();
        int bestSlot = -1;
        float bestScore = 0.0f;
        float lockedScore = 0.0f;

        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            ref TrackedTarget target = ref _tracks[trackIndex];
            if (!target.Active || !target.Confirmed)
            {
                continue;
            }

            float score = ScoreTrack(in target, trackIndex == lockedSlot, preferredDwellSec, hasFace);
            if (score <= 0.0f)
            {
                continue;
            }

            if (trackIndex == lockedSlot)
            {
                lockedScore = score;
            }

            if (score > bestScore)
            {
                bestScore = score;
                bestSlot = trackIndex;
            }
        }

        if (lockedSlot < 0
            || !_tracks[lockedSlot].Active
            || !_tracks[lockedSlot].Confirmed
            || lockedScore <= 0.0f
            || bestSlot == lockedSlot)
        {
            return bestSlot;
        }

        ref TrackedTarget current = ref _tracks[lockedSlot];
        float minHold = current.IsFace ? MinFaceLockDwellSec : MinMotionLockDwellSec;
        if (current.DwellSec < minHold)
        {
            bool challengerIsFace = bestSlot >= 0 && _tracks[bestSlot].IsFace;
            float requiredRatio = current.IsFace ? 2.2f : challengerIsFace ? 1.15f : 1.9f;
            if (bestScore < lockedScore * requiredRatio)
            {
                return lockedSlot;
            }
        }

        return bestSlot;
    }

    private void MatchFaces(ReadOnlySpan<FaceAnchor> faces, Span<bool> matched, float dt)
    {
        for (int fi = 0; fi < faces.Length; fi++)
        {
            FaceAnchor face = faces[fi];
            int slot = FindBestFaceSlot(face, matched);
            if (slot >= 0)
            {
                matched[slot] = true;
                UpdateFaceTrack(ref _tracks[slot], face, dt);
            }
            else
            {
                int freeSlot = FindFreeOrWeakestSlot(matched, preferNonFace: true);
                if (freeSlot >= 0)
                {
                    matched[freeSlot] = true;
                    InitializeFaceTrack(ref _tracks[freeSlot], face);
                }
            }
        }
    }

    private float MatchMotionClusters(ReadOnlySpan<SalientCluster> clusters, Span<bool> matched, float dt)
    {
        float arousal = 0.0f;
        for (int ci = 0; ci < clusters.Length; ci++)
        {
            SalientCluster cluster = clusters[ci];
            if (TryAbsorbIntoFaceBody(ref cluster))
            {
                continue;
            }

            int slot = FindBestMotionSlot(cluster, matched, dt);
            if (slot >= 0)
            {
                matched[slot] = true;
                arousal += UpdateMotionTrack(ref _tracks[slot], cluster, dt);
            }
            else
            {
                int freeSlot = FindFreeOrWeakestSlot(matched, preferNonFace: true);
                if (freeSlot >= 0)
                {
                    matched[freeSlot] = true;
                    arousal += InitializeMotionTrack(ref _tracks[freeSlot], cluster);
                }
            }
        }

        return arousal;
    }

    private bool TryAbsorbIntoFaceBody(ref SalientCluster cluster)
    {
        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            ref TrackedTarget target = ref _tracks[trackIndex];
            if (!target.Active || !target.IsFace)
            {
                continue;
            }

            float bodyHalfWidth = Math.Max(0.24f, target.EyeHalfSpanX * 3.8f);
            float dx = MathF.Abs(cluster.CenterX - target.PositionX);
            if (dx > bodyHalfWidth || cluster.CenterY > target.PositionY + 0.14f || cluster.CenterY < target.PositionY - 0.90f)
            {
                continue;
            }

            target.StaticHoldSec = 0.0f;
            target.FaceConfidence = Math.Min(1.5f, target.FaceConfidence + 0.06f);
            if (cluster.Novelty < 5.5f || cluster.Energy < 55.0f)
            {
                return true;
            }

            cluster = cluster with { Energy = cluster.Energy * 0.42f };
            return false;
        }

        return false;
    }

    private void UpdateUnmatched(ReadOnlySpan<bool> matched, ref int lockedSlot, float dt)
    {
        float motionDecay = MathF.Exp(-dt / MotionIorDecayTauSec);
        float faceDecay = MathF.Exp(-dt / FaceIorDecayTauSec);

        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            ref TrackedTarget target = ref _tracks[trackIndex];
            if (!target.Active)
            {
                continue;
            }

            if (trackIndex != lockedSlot)
            {
                target.InhibitionOfReturn *= target.IsFace ? faceDecay : motionDecay;
                target.DwellSec = Math.Max(0.0f, target.DwellSec - (dt * 0.5f));
            }

            if (matched[trackIndex])
            {
                continue;
            }

            target.MissedSec += dt;
            if (target.IsFace)
            {
                target.StaticHoldSec += dt;
                target.FaceConfidence *= MathF.Exp(-dt / FaceMissedDecayTauSec);
                if (target.MissedSec > FaceMaxMissedSec)
                {
                    target.Active = false;
                    if (lockedSlot == trackIndex)
                    {
                        lockedSlot = -1;
                    }
                }
            }
            else
            {
                target.PositionX = Math.Clamp(target.PositionX + (target.Vx * dt * 0.45f), -1.0f, 1.0f);
                target.HeadY = Math.Clamp(target.HeadY + (target.Vy * dt * 0.45f), -1.0f, 1.0f);
                target.Energy *= MathF.Exp(-dt / MotionMissedDecayTauSec);
                if (target.MissedSec > MotionMaxMissedSec)
                {
                    target.Active = false;
                    if (lockedSlot == trackIndex)
                    {
                        lockedSlot = -1;
                    }
                }
            }
        }
    }

    private int FindBestFaceSlot(FaceAnchor face, ReadOnlySpan<bool> matched)
    {
        int bestSlot = -1;
        float bestDist = FaceMatchRadius;
        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            ref TrackedTarget target = ref _tracks[trackIndex];
            if (!target.Active || matched[trackIndex] || !target.IsFace)
            {
                continue;
            }

            float dx = face.CenterX - target.PositionX;
            float dy = face.CenterY - target.PositionY;
            float dist = MathF.Sqrt((dx * dx) + (dy * dy));
            if (dist < bestDist)
            {
                bestDist = dist;
                bestSlot = trackIndex;
            }
        }

        return bestSlot;
    }

    private int FindBestMotionSlot(SalientCluster cluster, ReadOnlySpan<bool> matched, float dt)
    {
        int bestSlot = -1;
        float bestDist = MotionMatchRadius;
        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            ref TrackedTarget target = ref _tracks[trackIndex];
            if (!target.Active || matched[trackIndex] || target.IsFace)
            {
                continue;
            }

            float predX = target.PositionX + (target.Vx * dt);
            float predY = target.PositionY + (target.Vy * dt);
            float dx = cluster.CenterX - predX;
            float dy = cluster.CenterY - predY;
            float dist = MathF.Sqrt((dx * dx) + (dy * dy));
            if (dist < bestDist)
            {
                bestDist = dist;
                bestSlot = trackIndex;
            }
        }

        return bestSlot;
    }

    private int FindFreeOrWeakestSlot(ReadOnlySpan<bool> matched, bool preferNonFace)
    {
        int weakest = -1;
        float lowestWeight = float.MaxValue;
        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            if (!_tracks[trackIndex].Active)
            {
                return trackIndex;
            }

            if (matched[trackIndex])
            {
                continue;
            }

            float weight = _tracks[trackIndex].IsFace
                ? (preferNonFace ? 200.0f : 0.0f) + (_tracks[trackIndex].FaceConfidence * 50.0f)
                : _tracks[trackIndex].Energy;
            if (weight < lowestWeight)
            {
                lowestWeight = weight;
                weakest = trackIndex;
            }
        }

        return weakest;
    }

    private static void InitializeFaceTrack(ref TrackedTarget track, FaceAnchor face)
    {
        track = new TrackedTarget
        {
            Active = true,
            Confirmed = false,
            IsFace = true,
            PositionX = face.CenterX,
            PositionY = face.CenterY,
            HeadY = face.CenterY,
            FaceConfidence = face.Confidence,
            EyeHalfSpanX = face.EyeHalfSpanX,
            AreaFraction = Math.Clamp(face.EyeHalfSpanX * face.EyeHalfSpanX * 4.5f, 0.02f, 0.30f),
        };
    }

    private static void UpdateFaceTrack(ref TrackedTarget track, FaceAnchor face, float dt)
    {
        const float Alpha = 0.32f;
        float dx = face.CenterX - track.PositionX;
        float dy = face.CenterY - track.PositionY;
        track.PositionX += Alpha * dx;
        track.PositionY += Alpha * dy;
        track.HeadY = track.PositionY;
        track.Vx = Math.Clamp(dx / dt * 0.25f, -1.2f, 1.2f);
        track.Vy = Math.Clamp(dy / dt * 0.25f, -1.0f, 1.0f);
        track.FaceConfidence = (track.FaceConfidence * 0.65f) + (face.Confidence * 0.35f);
        track.EyeHalfSpanX = (track.EyeHalfSpanX * 0.70f) + (face.EyeHalfSpanX * 0.30f);
        track.AreaFraction = Math.Clamp(track.EyeHalfSpanX * track.EyeHalfSpanX * 4.5f, 0.02f, 0.30f);
        track.AgeSec += dt;
        track.MissedSec = 0.0f;

        if ((dx * dx) + (dy * dy) > 0.00018f)
        {
            track.StaticHoldSec = 0.0f;
        }
        else
        {
            track.StaticHoldSec += dt;
        }

        if (!track.Confirmed && (track.AgeSec >= FaceConfirmAgeSec || (track.AgeSec >= 0.10f && track.FaceConfidence >= 0.72f)))
        {
            track.Confirmed = true;
        }
    }

    private static float InitializeMotionTrack(ref TrackedTarget track, SalientCluster cluster)
    {
        bool instant = IsStrongSuddenOnset(cluster);
        track = new TrackedTarget
        {
            Active = true,
            Confirmed = instant,
            IsFace = false,
            PositionX = cluster.CenterX,
            PositionY = cluster.CenterY,
            HeadY = cluster.HeadBiasY,
            Energy = cluster.Energy,
            Novelty = cluster.Novelty,
            AreaFraction = cluster.AreaFraction,
        };
        return instant ? 0.26f : 0.0f;
    }

    private static float UpdateMotionTrack(ref TrackedTarget track, SalientCluster cluster, float dt)
    {
        float rx = cluster.CenterX - track.PositionX;
        float ry = cluster.HeadBiasY - track.HeadY;
        const float Alpha = 0.40f;
        const float Beta = 0.14f;

        track.PositionX += Alpha * rx;
        track.PositionY += Alpha * (cluster.CenterY - track.PositionY);
        track.HeadY += Alpha * ry;
        track.Vx = Math.Clamp(track.Vx + (Beta * rx / dt), -2.2f, 2.2f);
        track.Vy = Math.Clamp(track.Vy + (Beta * ry / dt), -1.8f, 1.8f);
        track.Energy = (track.Energy * 0.58f) + (cluster.Energy * 0.42f);
        track.Novelty = Math.Max(track.Novelty * 0.68f, cluster.Novelty);
        track.AreaFraction = (track.AreaFraction * 0.65f) + (cluster.AreaFraction * 0.35f);
        track.AgeSec += dt;
        track.MissedSec = 0.0f;

        if (!track.Confirmed && (track.AgeSec >= MotionConfirmAgeSec || IsStrongSuddenOnset(cluster)))
        {
            track.Confirmed = true;
            return Math.Min(0.35f, cluster.Novelty * 0.08f);
        }

        return 0.0f;
    }

    private static bool IsStrongSuddenOnset(SalientCluster cluster) =>
        (cluster.Novelty >= 3.8f && cluster.Energy >= 40.0f && cluster.AreaFraction >= 0.05f)
        || (cluster.Novelty >= 5.2f && cluster.Energy >= 30.0f && cluster.AreaFraction >= 0.025f);

    private static float ScoreTrack(in TrackedTarget target, bool isLocked, float preferredDwellSec, bool hasFace)
    {
        if (target.IsFace)
        {
            float staticFade = target.StaticHoldSec > 18.0f ? MathF.Exp(-(target.StaticHoldSec - 18.0f) / 14.0f) : 1.0f;
            float baseScore = (26.0f + (target.FaceConfidence * 44.0f)) * staticFade;
            float iorFactor = 1.0f / (1.0f + target.InhibitionOfReturn);
            float lockBonus = isLocked && target.DwellSec < preferredDwellSec ? 1.55f : 1.0f;
            return baseScore * iorFactor * lockBonus;
        }

        float mIor = 1.0f / (1.0f + (target.InhibitionOfReturn * 1.35f));
        float novelty = 1.0f + Math.Min(1.2f, target.Novelty * 0.22f);
        float mLock = isLocked && target.DwellSec < preferredDwellSec ? 1.35f : 1.0f;
        float motionScore = target.Energy * novelty * mIor * mLock;
        float minGate = hasFace ? MinMotionScoreWithFace : MinMotionScoreIdle;
        return motionScore >= minGate ? motionScore : 0.0f;
    }

    private bool HasConfirmedFace()
    {
        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            if (_tracks[trackIndex].Active && _tracks[trackIndex].Confirmed && _tracks[trackIndex].IsFace)
            {
                return true;
            }
        }

        return false;
    }

    private int CountOtherConfirmedTargets(int excludeSlot)
    {
        int count = 0;
        for (int trackIndex = 0; trackIndex < MaxTracks; trackIndex++)
        {
            if (trackIndex != excludeSlot && _tracks[trackIndex].Active && _tracks[trackIndex].Confirmed)
            {
                count++;
            }
        }

        return count;
    }
}
