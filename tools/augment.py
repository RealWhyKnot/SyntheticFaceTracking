from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from clips import FACE_RATE, SAMPLE_RATE, SAMPLES_PER_FRAME
from torch import Tensor
from torch_ops import irfft, rfft, rfftfreq

WARMUP_FRAMES = FACE_RATE // 2


@dataclass(frozen=True)
class AugmentedWaveforms:
    clean_audio: Tensor
    noisy_audio: Tensor
    face: Tensor
    weight: Tensor
    phones: Tensor | None
    is_silent: Tensor


def _bucket_size(count: int) -> int:
    return ((count + 7) // 8) * 8


def coloured_noise(size: int, count: int, alpha: Tensor, device: torch.device) -> Tensor:
    if size == 0 or count == 0:
        return torch.empty(size, count, device=device)
    padded = _bucket_size(size)
    white = torch.randn(padded, count, device=device)
    spectrum = rfft(white, size=count, dim=1)
    freqs = rfftfreq(count, SAMPLE_RATE, device).clamp_min(20.0)
    if padded > size:
        alpha_pad = torch.cat([alpha, alpha[:1].expand(padded - size, -1)], dim=0)
    else:
        alpha_pad = alpha
    shaping = freqs[None, :].pow(-0.5 * alpha_pad)
    shaping[:, 0] = 0.0
    coloured = irfft(spectrum * shaping, size=count, dim=1)[:size]
    rms = coloured.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    return coloured / rms


def _match_rms(audio: Tensor, target_rms: Tensor) -> Tensor:
    current = audio.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
    return audio * (target_rms / current)


def apply_mic_eq(audio: Tensor, device: torch.device) -> Tensor:
    size, count = audio.shape
    if size == 0 or count == 0:
        return audio
    rms = audio.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
    padded = _bucket_size(size)
    work = torch.nn.functional.pad(audio, (0, 0, 0, padded - size)) if padded > size else audio
    freqs = rfftfreq(count, SAMPLE_RATE, device)[None, :]
    low_cut = torch.empty(padded, 1, device=device).uniform_(90.0, 340.0)
    high_cut = torch.empty(padded, 1, device=device).uniform_(3000.0, 6600.0)
    high_pass = 1.0 / torch.sqrt(1.0 + (low_cut / freqs.clamp_min(1.0)).pow(4.0))
    low_pass = 1.0 / torch.sqrt(1.0 + (freqs / high_cut).pow(4.0))
    mode = torch.randint(0, 3, (padded, 1), device=device)
    response = torch.where(mode == 0, high_pass * low_pass, torch.where(mode == 1, low_pass, high_pass))
    response[:, 0] = 0.0
    filtered = irfft(rfft(work, size=count, dim=1) * response, size=count, dim=1)[:size]
    return _match_rms(filtered, rms)


def apply_room_reverb(audio: Tensor, device: torch.device) -> Tensor:
    size, count = audio.shape
    if size == 0 or count == 0:
        return audio
    rms = audio.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
    padded = _bucket_size(size)
    work = torch.nn.functional.pad(audio, (0, 0, 0, padded - size)) if padded > size else audio
    ir_len = min(count, int(0.32 * SAMPLE_RATE))
    times = torch.arange(ir_len, device=device, dtype=torch.float32)[None, :] / SAMPLE_RATE
    rt60 = torch.empty(padded, 1, device=device).uniform_(0.08, 0.30)
    decay = torch.exp(-6.907755 * times / rt60)
    tail = torch.randn(padded, ir_len, device=device) * decay
    tail[:, :40] = 0.0
    tail_norm = tail.square().sum(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    wet_ratio = torch.empty(padded, 1, device=device).uniform_(0.12, 0.38)
    ir = tail * (wet_ratio / tail_norm)
    ir[:, 0] = 1.0
    fft_size = 1 << (count + ir_len - 1).bit_length()
    convolved = irfft(rfft(work, size=fft_size, dim=1) * rfft(ir, size=fft_size, dim=1), size=fft_size, dim=1)[
        :size, :count
    ]
    return _match_rms(convolved, rms)


def _harmonic_hum(size: int, count: int, device: torch.device) -> Tensor:
    times = torch.arange(count, device=device, dtype=torch.float32)[None, :] / SAMPLE_RATE
    base_hz = torch.where(torch.rand(size, 1, device=device) < 0.5, 60.0, 50.0)
    phase1 = torch.rand(size, 1, device=device) * (2.0 * math.pi)
    phase2 = torch.rand(size, 1, device=device) * (2.0 * math.pi)
    phase3 = torch.rand(size, 1, device=device) * (2.0 * math.pi)
    use_harmonics = (torch.rand(size, 1, device=device) < 0.5).float()
    h2 = torch.empty(size, 1, device=device).uniform_(0.2, 0.6) * use_harmonics
    h3 = torch.empty(size, 1, device=device).uniform_(0.1, 0.4) * use_harmonics
    hum = (
        torch.sin(2.0 * math.pi * base_hz * times + phase1)
        + h2 * torch.sin(4.0 * math.pi * base_hz * times + phase2)
        + h3 * torch.sin(6.0 * math.pi * base_hz * times + phase3)
    )
    rms = hum.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    return hum / rms


def _impulsive_clicks(size: int, count: int, device: torch.device) -> Tensor:
    padded = _bucket_size(size)
    pulses = (torch.rand(padded, count, device=device) < 0.00018).float() * torch.randn(padded, count, device=device)
    kernel_len = 64
    decay = torch.exp(-torch.arange(kernel_len, device=device, dtype=torch.float32) / 10.0)
    fft_size = 1 << (count + kernel_len - 1).bit_length()
    clicks = irfft(rfft(pulses, size=fft_size, dim=1) * rfft(decay, size=fft_size)[None, :], size=fft_size, dim=1)[
        :size, :count
    ]
    rms = clicks.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    return clicks / rms


def silent_room_audio(size: int, count: int, device: torch.device) -> Tensor:
    if size == 0 or count == 0:
        return torch.empty(size, count, device=device)
    kind = torch.randint(0, 8, (size, 1), device=device)
    amp_db = torch.empty(size, 1, device=device).uniform_(-75.0, -30.0)
    amp = 10.0 ** (amp_db / 20.0)
    alpha = torch.where(
        kind == 1,
        torch.zeros(size, 1, device=device),
        torch.where(
            kind == 2,
            torch.empty(size, 1, device=device).uniform_(0.7, 1.4),
            torch.empty(size, 1, device=device).uniform_(1.4, 2.3),
        ),
    )
    noise = coloured_noise(size, count, alpha, device)
    out = torch.where(kind == 0, torch.zeros_like(noise), noise)
    hum_idx = torch.nonzero(kind.squeeze(1) == 4, as_tuple=True)[0]
    if hum_idx.numel() > 0:
        hum_n = int(hum_idx.numel())
        hum_sig = _harmonic_hum(hum_n, count, device)
        hum_noise_kind = torch.randint(0, 3, (hum_n, 1), device=device)
        hum_alpha = torch.where(
            hum_noise_kind == 0,
            torch.zeros(hum_n, 1, device=device),
            torch.where(
                hum_noise_kind == 1,
                torch.empty(hum_n, 1, device=device).uniform_(0.7, 1.3),
                torch.empty(hum_n, 1, device=device).uniform_(1.4, 2.2),
            ),
        )
        hum_bg = coloured_noise(hum_n, count, hum_alpha, device)
        pure_hum = torch.rand(hum_n, 1, device=device) < 0.35
        mix = torch.where(
            pure_hum,
            torch.ones(hum_n, 1, device=device),
            torch.empty(hum_n, 1, device=device).uniform_(0.35, 0.85),
        )
        out[hum_idx] = mix * hum_sig + (1.0 - mix) * hum_bg
    click_idx = torch.nonzero(kind.squeeze(1) == 5, as_tuple=True)[0]
    if click_idx.numel() > 0:
        out[click_idx] = 0.70 * _impulsive_clicks(int(click_idx.numel()), count, device) + 0.30 * noise[click_idx]
    bp_idx = torch.nonzero(kind.squeeze(1) == 6, as_tuple=True)[0]
    if bp_idx.numel() > 0:
        bp_n = int(bp_idx.numel())
        bp_alpha = torch.empty(bp_n, 1, device=device).uniform_(0.0, 1.8)
        out[bp_idx] = apply_mic_eq(coloured_noise(bp_n, count, bp_alpha, device), device)
    flut_idx = torch.nonzero(kind.squeeze(1) == 7, as_tuple=True)[0]
    if flut_idx.numel() > 0:
        fl_n = int(flut_idx.numel())
        fl_alpha = torch.empty(fl_n, 1, device=device).uniform_(0.2, 1.8)
        base_res = apply_mic_eq(coloured_noise(fl_n, count, fl_alpha, device), device)
        times = torch.arange(count, device=device, dtype=torch.float32)[None, :] / SAMPLE_RATE
        rate = torch.empty(fl_n, 1, device=device).uniform_(1.5, 7.5)
        phase = torch.rand(fl_n, 1, device=device) * (2.0 * math.pi)
        env = 0.25 + 0.75 * (0.5 + 0.5 * torch.sin(2.0 * math.pi * rate * times + phase))
        out[flut_idx] = base_res * env
    return out * amp


def augment_waveforms(
    audio: Tensor,
    face: Tensor,
    weight: Tensor,
    phones: Tensor | None,
    mic_corrupt: bool = True,
) -> AugmentedWaveforms:
    size, count = audio.shape
    if size == 0 or count < SAMPLES_PER_FRAME:
        return AugmentedWaveforms(
            clean_audio=audio.clone(),
            noisy_audio=audio.clone(),
            face=face.clone(),
            weight=weight.clone(),
            phones=phones.clone() if phones is not None else None,
            is_silent=torch.zeros(size, 1, device=audio.device, dtype=torch.bool),
        )
    frames = count // SAMPLES_PER_FRAME
    usable = frames * SAMPLES_PER_FRAME
    device = audio.device
    blocks = audio[:, :usable].reshape(size, frames, SAMPLES_PER_FRAME)
    level = blocks.square().mean(-1).sqrt()

    voiced = torch.quantile(level, 0.90, dim=1, keepdim=True)
    has_voice = voiced > 0.005
    wanted = 10.0 ** ((torch.rand(size, 1, device=device) * 28.0 - 40.0) / 20.0)
    gain = torch.where(has_voice, wanted / voiced.clamp_min(1e-4), torch.ones_like(voiced))
    blocks = blocks * gain[:, :, None]
    tail = audio[:, usable:] * gain if usable < count else None
    clean_audio = (
        blocks.reshape(size, usable) if tail is None else torch.cat([blocks.reshape(size, usable), tail], dim=1)
    )

    gate = torch.quantile(level * gain, 0.30, dim=1, keepdim=True)
    gated = torch.rand(size, 1, device=device) < 0.35
    blocks = torch.where((gated & (level * gain < gate))[:, :, None], 0.0, blocks)
    noisy_audio = (
        blocks.reshape(size, usable) if tail is None else torch.cat([blocks.reshape(size, usable), tail], dim=1)
    )

    tilt = (torch.rand(size, 1, device=device) - 0.5) * 0.8
    noisy_audio = (noisy_audio + tilt * torch.nn.functional.pad(noisy_audio[:, :-1], (1, 0))).clone()

    if mic_corrupt:
        corrupt_roll = torch.rand(size, device=device)
        eq_idx = torch.nonzero((corrupt_roll >= 0.65) & (corrupt_roll < 0.75), as_tuple=True)[0]
        if eq_idx.numel() > 0:
            noisy_audio[eq_idx] = apply_mic_eq(noisy_audio[eq_idx], device)
        rev_idx = torch.nonzero((corrupt_roll >= 0.75) & (corrupt_roll < 0.85), as_tuple=True)[0]
        if rev_idx.numel() > 0:
            noisy_audio[rev_idx] = apply_room_reverb(noisy_audio[rev_idx], device)
        comp_idx = torch.nonzero((corrupt_roll >= 0.85) & (corrupt_roll < 0.92), as_tuple=True)[0]
        if comp_idx.numel() > 0:
            sub = noisy_audio[comp_idx]
            drive = torch.empty(int(comp_idx.numel()), 1, device=device).uniform_(1.6, 4.0)
            rms_ref = sub.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
            noisy_audio[comp_idx] = _match_rms(torch.tanh(sub * drive), rms_ref)
        chat_idx = torch.nonzero((corrupt_roll >= 0.92) & (corrupt_roll < 1.0), as_tuple=True)[0]
        if chat_idx.numel() > 0:
            sub = noisy_audio[chat_idx]
            other = clean_audio[(chat_idx + 1) % size]
            rms_ref = sub.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
            other_rms = other.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
            chatter_gain = 10.0 ** (torch.empty(int(chat_idx.numel()), 1, device=device).uniform_(-20.0, -11.0) / 20.0)
            noisy_audio[chat_idx] = sub + other * (rms_ref / other_rms) * chatter_gain

    noise_prob = 0.35 if mic_corrupt else 0.45
    noisy_idx = torch.nonzero(torch.rand(size, device=device) < noise_prob, as_tuple=True)[0]
    if noisy_idx.numel() > 0:
        n_count = int(noisy_idx.numel())
        noise_alpha = torch.empty(n_count, 1, device=device).uniform_(0.0, 2.2)
        min_snr = 12.0 if mic_corrupt else 16.0
        noise_db = -torch.empty(n_count, 1, device=device).uniform_(min_snr, 46.0)
        bg_noise = coloured_noise(n_count, count, noise_alpha, device)
        noisy_audio[noisy_idx] = noisy_audio[noisy_idx] + bg_noise * wanted[noisy_idx] * (10.0 ** (noise_db / 20.0))

    silent_prob = 0.10 if mic_corrupt else 0.08
    is_silent = torch.rand(size, 1, device=device) < silent_prob
    sil_idx = torch.nonzero(is_silent.squeeze(1), as_tuple=True)[0]
    if sil_idx.numel() > 0:
        noisy_audio[sil_idx] = silent_room_audio(int(sil_idx.numel()), count, device)
        clean_audio = clean_audio.clone()
        clean_audio[sil_idx] = 0.0
    silent_frames = is_silent[:, :, None]
    face = torch.where(silent_frames, torch.zeros_like(face), face)
    weight = torch.where(silent_frames, torch.ones_like(weight), weight)
    if phones is not None:
        phones = torch.where(is_silent, torch.zeros_like(phones), phones)

    if frames > WARMUP_FRAMES + 90:
        do_mute = (~is_silent) & (torch.rand(size, 1, device=device) < 0.08)
        mute_idx = torch.nonzero(do_mute.squeeze(1), as_tuple=True)[0]
        if mute_idx.numel() > 0:
            grid = torch.arange(frames, device=device)[None, :]
            start = torch.randint(WARMUP_FRAMES, frames - 90, (size, 1), device=device)
            span = torch.randint(50, min(120, frames - WARMUP_FRAMES), (size, 1), device=device)
            in_mute = do_mute & (grid >= start) & (grid < start + span)
            in_release = do_mute & (grid >= start) & (grid < start + 15)
            in_zero = do_mute & (grid >= start + 15) & (grid < start + span)
            sample_mute = in_mute.repeat_interleave(SAMPLES_PER_FRAME, dim=1)
            if sample_mute.shape[1] < count:
                tail = sample_mute[:, -1:].expand(size, count - sample_mute.shape[1])
                sample_mute = torch.cat((sample_mute, tail), dim=1)
            mute_room = torch.zeros_like(noisy_audio)
            mute_room[mute_idx] = silent_room_audio(int(mute_idx.numel()), count, device)
            use_room_floor = torch.rand(size, 1, device=device) < 0.55
            mute_fill = torch.where(use_room_floor, mute_room, torch.zeros_like(noisy_audio))
            noisy_audio = torch.where(sample_mute, mute_fill, noisy_audio)
            clean_audio = torch.where(sample_mute, torch.zeros_like(clean_audio), clean_audio)
            face = torch.where(in_zero[:, :, None], torch.zeros_like(face), face)
            weight = torch.where(in_release[:, :, None], torch.zeros_like(weight), weight)
            weight = torch.where(in_zero[:, :, None], torch.ones_like(weight), weight)
            if phones is not None:
                phones = torch.where(in_zero, torch.zeros_like(phones), phones)

    return AugmentedWaveforms(
        clean_audio=clean_audio.clamp(-1.0, 1.0),
        noisy_audio=noisy_audio.clamp(-1.0, 1.0),
        face=face,
        weight=weight,
        phones=phones,
        is_silent=is_silent,
    )
