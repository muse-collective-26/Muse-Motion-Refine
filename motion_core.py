"""Muse Motion Refine core. [2026-11-03]

Fast motion smears in H3 because one video latent token covers four frames. The fix
re-renders a fast stretch as a slowed copy of itself (each fast frame repeated, so
the model gets more frames for the same movement), then keeps one copy of each
source frame so the clip is back at normal speed.

Everything here is pure torch / numpy maths on decoded frames and audio; no model.
Our own implementation, written from the published description of the method.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

FPS = 24

# [2026-11-03] Sensitivity -> (quantile of the clip's own motion treated as "fast",
# absolute floor, burst ratio). A frame is fast only above all three: the clip's own
# quantile, the floor (a calm clip is never stretched), and `ratio` x the clip's
# median motion (steady fast motion such as an orbit is not a burst and does not
# smear the same way; measured: an orbit render's peak was only 1.5x its median).
SENSITIVITY = {
    "low": (0.90, 0.045, 2.5),
    "medium": (0.82, 0.032, 2.0),
    "high": (0.72, 0.022, 1.6),
}


def grid_length(n):
    """Next H3 frame count (17k + 5) at or above n."""
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def _small_grey(images, size):
    """[N,H,W,C] 0..1 -> [N,h,w] luminance with short side `size`."""
    x = images[..., :3].float()
    grey = (x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114).unsqueeze(1)
    h, w = grey.shape[-2:]
    scale = size / float(min(h, w))
    if scale < 1:
        grey = F.interpolate(grey, size=(max(8, round(h * scale)), max(8, round(w * scale))), mode="area")
    return grey[:, 0]


def motion_profile(images, size=96, max_shift=6):
    """Per-frame motion after removing whole-frame camera shifts.

    speed[t] is the mean absolute change from frame t-1 to frame t, measured after
    sliding frame t-1 by the small whole-pixel offset that matches frame t best, so a
    pan or tilt does not count as subject motion. speed[0] = 0.
    """
    n = int(images.shape[0])
    if n < 2:
        return torch.zeros(n)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = _small_grey(images.to(device), size)
    prev, cur = g[:-1], g[1:]
    s = int(max_shift)
    best = None
    for dy in range(-s, s + 1, 2):
        for dx in range(-s, s + 1, 2):
            # Overlap of cur and prev shifted by (dy, dx).
            ys, ye = max(0, dy), cur.shape[-2] + min(0, dy)
            xs, xe = max(0, dx), cur.shape[-1] + min(0, dx)
            a = cur[:, ys:ye, xs:xe]
            b = prev[:, ys - dy:ye - dy, xs - dx:xe - dx]
            d = (a - b).abs().mean(dim=(-2, -1))
            best = d if best is None else torch.minimum(best, d)
    return torch.cat([torch.zeros(1, device=best.device), best]).float().cpu()


def _rolling_mean(x, k):
    if k <= 1 or x.numel() < 2:
        return x.clone()
    pad = k // 2
    y = F.pad(x.view(1, 1, -1), (pad, k - 1 - pad), mode="replicate")
    return F.avg_pool1d(y, k, stride=1).view(-1)


def plan_holds(speed, sensitivity="medium", max_hold=4, bridge=6,
               protect_start=0, protect_end=0):
    """Integer hold (repeat count, 1..max_hold) per frame, plus a short report dict.

    Frames whose 4-frame motion (one latent token's worth) is above both the clip's
    own threshold and an absolute floor get a hold of 2..max_hold scaled by how fast
    they are. Short calm gaps inside one burst are bridged, holds change by at most 1
    between neighbours (no sudden speed steps), and protected frames stay at 1.
    """
    q, floor, ratio = SENSITIVITY.get(str(sensitivity).lower(), SENSITIVITY["medium"])
    n = int(speed.numel())
    holds = torch.ones(n, dtype=torch.long)
    info = dict(frames=n, threshold=0.0, peak=0.0, fast_frames=0)
    if n < 8:
        return holds, info
    token = _rolling_mean(speed.float(), 4)
    usable = torch.ones(n, dtype=torch.bool)
    if protect_start:
        usable[:int(protect_start)] = False
    if protect_end:
        usable[n - int(protect_end):] = False
    if not usable.any():
        return holds, info
    thr = max(float(torch.quantile(token[usable], q)), floor,
              float(torch.median(token[usable])) * ratio)
    peak = float(token[usable].max())
    info.update(threshold=round(thr, 4), peak=round(peak, 4))
    if peak <= thr:
        return holds, info
    level = ((token - thr) / max(peak - thr, 1e-6)).clamp(0, 1)
    hot = (token > thr) & usable
    max_hold = max(2, int(max_hold))
    raw = torch.where(hot, 2 + torch.round(level * (max_hold - 2)).long(), torch.ones_like(holds))

    # Bridge: a calm dip of up to `bridge` frames between two fast frames stays slowed.
    idx = torch.nonzero(raw > 1).view(-1).tolist()
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= bridge + 1:
            raw[a + 1:b] = torch.maximum(raw[a + 1:b], torch.full_like(raw[a + 1:b], 2))

    # Ramp up: widen shoulders so the hold never jumps by more than 1.
    h = raw.clone()
    for t in range(1, n):
        h[t] = max(int(h[t]), int(h[t - 1]) - 1)
    for t in range(n - 2, -1, -1):
        h[t] = max(int(h[t]), int(h[t + 1]) - 1)
    # Protected frames stay real-time; ramp down into them instead of stepping.
    h[~usable] = 1
    for t in range(1, n):
        h[t] = min(int(h[t]), int(h[t - 1]) + 1)
    for t in range(n - 2, -1, -1):
        h[t] = min(int(h[t]), int(h[t + 1]) + 1)
    info["fast_frames"] = int(hot.sum())
    return h.clamp(1, max_hold), info


def windows_from_holds(holds, handle=8, gap=36, protect_start=0, protect_end=0, min_len=49):
    """Frame ranges [start, end) to regenerate: each burst of held frames plus
    `handle` real-time frames either side (used for the cross-fade). Bursts closer
    than `gap` frames share a window. Short windows grow to `min_len` frames (about
    2 s) where room allows: very short H3 clips render worse than short ones."""
    n = int(holds.numel())
    idx = torch.nonzero(holds > 1).view(-1).tolist()
    if not idx:
        return []
    spans, s, e = [], idx[0], idx[0]
    for t in idx[1:]:
        if t - e > gap:
            spans.append((s, e + 1))
            s = t
        e = t
    spans.append((s, e + 1))
    lo, hi = int(protect_start), n - int(protect_end)
    out = []
    for s, e in spans:
        a, b = max(lo, s - handle), min(hi, e + handle)
        grow = max(0, min_len - (b - a))
        a = max(lo, a - grow // 2)
        b = min(hi, b + (min_len - (b - a)) if b - a < min_len else b)
        if b - a >= 8:
            out.append((a, b))
    # Growing can make neighbours overlap: merge them.
    merged = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def fit_window(holds, start, end, max_frames):
    """Lower the window's holds until its stretched length fits `max_frames` (H3's
    trained range). Returns the holds to use for this window (a copy) or None."""
    h = holds[start:end].clone()
    while grid_length(int(h.sum())) > max_frames:
        top = int(h.max())
        if top <= 1:
            return None
        if top == 2:
            # Still too long at the smallest slow-down: keep only the centre of the burst.
            return None
        h = torch.where(h == top, h - 1, h)
    return h


def stretch_frames(frames, holds):
    """Repeat each frame by its hold. Returns stretched frames and each source frame's
    position in the stretched sequence (its first copy)."""
    holds = holds.to(frames.device)
    stretched = torch.repeat_interleave(frames, holds, dim=0)
    starts = torch.cumsum(holds, 0) - holds
    return stretched, starts.cpu()


def pad_to_grid(frames):
    n = int(frames.shape[0])
    target = grid_length(n)
    if target == n:
        return frames, 0
    tail = frames[-1:].expand(target - n, *frames.shape[1:])
    return torch.cat([frames, tail], 0), target - n


def stretch_audio(waveform, sample_rate, holds, start_frame, padded_frames):
    """Slow the audio under a window by the same holds, so speech and mouth movement
    stay matched on the stretched clock. waveform [B,C,L]; returns [B,C,L'] covering
    `padded_frames` frames. Uses a smooth time map (each held frame spreads its own
    1/24 s of sound over its copies), not sample repetition."""
    holds_np = holds.cpu().numpy().astype(np.float64)
    starts = np.concatenate([[0.0], np.cumsum(holds_np)])          # stretched frame of each source frame start
    sources = np.arange(len(holds_np) + 1, dtype=np.float64)        # source frame index
    out_len = int(round(padded_frames / FPS * sample_rate))
    out_frames = np.arange(out_len, dtype=np.float64) / sample_rate * FPS
    src_frames = np.interp(out_frames, starts, sources) + float(start_frame)
    src_pos = src_frames / FPS * sample_rate
    w = waveform.float()
    L = w.shape[-1]
    i0 = np.clip(np.floor(src_pos).astype(np.int64), 0, max(0, L - 1))
    i1 = np.clip(i0 + 1, 0, max(0, L - 1))
    frac = torch.from_numpy((src_pos - np.floor(src_pos)).astype(np.float32)).to(w.device)
    a = w[..., torch.from_numpy(i0).to(w.device)]
    b = w[..., torch.from_numpy(i1).to(w.device)]
    out = a + (b - a) * frac
    # Past the window's real audio (grid padding) fade to silence.
    beyond = torch.from_numpy(src_pos >= L).to(w.device)
    return out.masked_fill(beyond, 0.0)


def recover(stretched, starts):
    """One frame per source frame: its first copy on the stretched clock."""
    return stretched[starts.to(stretched.device)]


def match_colour(new, ref):
    """Match per-channel mean and spread of `new` to `ref` (both [N,H,W,C])."""
    dims = (0, 1, 2)
    nm, ns = new.mean(dims, keepdim=True), new.std(dims, keepdim=True)
    rm, rs = ref.mean(dims, keepdim=True), ref.std(dims, keepdim=True)
    return ((new - nm) / ns.clamp_min(1e-4) * rs + rm).clamp(0, 1)


def splice(original, window_frames, start, fade):
    """Put the refined window back, cross-fading `fade` frames at each end."""
    out = original.clone()
    n = int(window_frames.shape[0])
    w = torch.ones(n, device=out.device)
    fade = max(0, min(int(fade), n // 2))
    if fade:
        ramp = torch.linspace(0, 1, fade + 2, device=out.device)[1:-1]
        w[:fade] = ramp
        w[n - fade:] = ramp.flip(0)
    w = w.view(-1, 1, 1, 1).to(out.dtype)
    seg = out[start:start + n]
    out[start:start + n] = seg * (1 - w) + window_frames.to(out.device, out.dtype) * w
    return out


def heat_strip(speed, holds, width=None, height=48):
    """Small picture of the plan: grey bars = motion, orange = stretched frames."""
    n = int(speed.numel())
    width = width or max(n, 64)
    img = torch.zeros(height, n, 3)
    top = float(speed.max()) or 1.0
    for t in range(n):
        bar = int(round(float(speed[t]) / top * (height - 4)))
        hold = int(holds[t])
        col = torch.tensor([0.35, 0.35, 0.35]) if hold <= 1 else torch.tensor([0.95, 0.55 + 0.1 * (4 - hold), 0.15])
        if bar:
            img[height - bar:, t] = col
    img = F.interpolate(img.permute(2, 0, 1).unsqueeze(0), size=(height, width), mode="nearest")
    return img[0].permute(1, 2, 0).unsqueeze(0)
