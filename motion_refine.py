"""Muse Motion Refine: the regeneration pass. [2026-11-03]

For each fast stretch of a finished clip: slow it down (repeat fast frames), encode it
with its slowed audio as a joint H3 latent, re-denoise only the last part of the
schedule (`inject`), decode, keep one frame per source frame, and cross-fade it back
in. Audio of the clip itself is never changed. Frame count never changes.
"""
import logging

import torch

from . import motion_core as mc

log = logging.getLogger("MuseMotionRefine")

STRIP_KEYS = ("minimax_keyframes", "minimax_frame_count")


def _default_execute(node_class, **kwargs):
    if hasattr(node_class, "execute"):
        return node_class.execute(**kwargs)
    return getattr(node_class(), node_class.FUNCTION)(**kwargs)


def _outputs(out):
    for attr in ("result", "args", "values", "outputs"):
        val = getattr(out, attr, None)
        if isinstance(val, (tuple, list)):
            return tuple(val)
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


def _window_conditioning(positive):
    """Same prompt and references, without anything tied to the original clip's
    frame positions (first/last-frame keyframes, frame count): the window is a new,
    longer clip whose content already comes from the init."""
    return [[c, {k: v for k, v in meta.items() if k not in STRIP_KEYS}] for c, meta in positive]


def plan(images, sensitivity="medium", max_hold=4, protect_start=0, protect_end=0):
    speed = mc.motion_profile(images)
    holds, info = mc.plan_holds(speed, sensitivity, max_hold, 6, protect_start, protect_end)
    windows = mc.windows_from_holds(holds, protect_start=protect_start, protect_end=protect_end)
    return dict(speed=speed, holds=holds, windows=windows, info=info)


def _fit(p, a, b, max_frames):
    """Holds for window [a, b) within max_frames stretched frames, shrinking the
    window around its fastest frame if even a 2x slow-down is too long."""
    h = mc.fit_window(p["holds"], a, b, max_frames)
    if h is not None:
        return a, b, h
    peak = a + int(torch.argmax(p["speed"][a:b]))
    span = max(16, (max_frames - 5) // 2)
    a2 = max(a, peak - span // 2)
    b2 = min(b, a2 + span)
    h = p["holds"][a2:b2].clamp(max=2)
    if mc.grid_length(int(h.sum())) > max_frames:
        return None
    return a2, b2, h


def refine_clip(images, model, positive, vae, sampler, seed, steps, scheduler,
                audio=None, audio_vae=None, inject=0.5, sensitivity="medium",
                max_hold=4, protect_start=0, protect_end=0, max_frames=362,
                colour_match=True, fade=8, execute=None, motion_plan=None, audio_offset=0):
    """Returns (images, report_text, plan). `images` [N,H,W,C] 0..1 (same N back).
    `audio_offset`: frames of audio before images[0] (audio that also covers a
    trimmed head)."""
    from nodes import NODE_CLASS_MAPPINGS as N
    run = execute or _default_execute
    p = motion_plan or plan(images, sensitivity, max_hold, protect_start, protect_end)
    info = p["info"]
    lines = [f"Motion refine: {info['frames']} frames, threshold {info['threshold']}, "
             f"peak {info['peak']}, fast frames {info['fast_frames']}."]
    if not p["windows"]:
        lines.append("No fast bursts found: clip left as it is.")
        return images, "\n".join(lines), p

    cond = _window_conditioning(positive)
    guider = _outputs(run(N["BasicGuider"], model=model, conditioning=cond))[0]
    sigmas = _outputs(run(N["BasicScheduler"], model=model, scheduler=scheduler, steps=int(steps), denoise=1.0))[0]
    skip = max(0, min(int(steps) - 1, int(round(int(steps) * (1.0 - float(inject))))))
    tail = _outputs(run(N["SplitSigmas"], sigmas=sigmas, step=skip))[1]
    out = images
    for wi, (a0, b0) in enumerate(p["windows"]):
        fitted = _fit(p, a0, b0, int(max_frames))
        if fitted is None:
            lines.append(f"Window {a0}-{b0}: too long to slow down within {max_frames} frames, skipped.")
            continue
        a, b, h = fitted
        seg = images[a:b]
        stretched, starts = mc.stretch_frames(seg, h)
        padded, pad = mc.pad_to_grid(stretched)
        frames = int(padded.shape[0])
        video = _outputs(run(N["VAEEncode"], pixels=padded, vae=vae))[0]
        from comfy_extras.nodes_minimax_h3 import temporal_shape
        t40 = temporal_shape(frames)[2]
        if audio is not None and audio_vae is not None:
            sr = int(audio["sample_rate"])
            wav = mc.stretch_audio(audio["waveform"], sr, h, a + int(audio_offset), frames)
            z = _outputs(run(N["VAEEncodeAudio"], audio={"waveform": wav, "sample_rate": sr}, vae=audio_vae))[0]["samples"]
            # [2026-11-03] Exact H3 audio-row length for this frame count (encoders can be off by one).
            z = z[..., :t40] if z.shape[-1] >= t40 else torch.cat(
                [z, torch.zeros(*z.shape[:-1], t40 - z.shape[-1], dtype=z.dtype, device=z.device)], -1)
            audio_lat = {"samples": z}
        else:
            # [2026-11-03] No audio: empty audio rows (H3 latents are always joint A/V).
            audio_lat = {"samples": torch.zeros([1, 32, 2, t40])}
        latent = _outputs(run(N["LTXVConcatAVLatent"], video_latent=video, audio_latent=audio_lat))[0]
        noise = _outputs(run(N["RandomNoise"], noise_seed=int(seed) + 1009 * (wi + 1)))[0]
        from . import muse_sage_guard   # [2026-11-30] SageAttention 32-bit guard (see muse_sage_guard)
        muse_sage_guard.guard_guider(guider)
        sampled = _outputs(run(N["SamplerCustomAdvanced"], noise=noise, guider=guider, sampler=sampler,
                                sigmas=tail, latent_image=latent))[0]
        video_out = _outputs(run(N["LTXVSeparateAVLatent"], av_latent=sampled))[0]
        decoded = _outputs(run(N["VAEDecode"], samples=video_out, vae=vae))[0]
        if decoded.ndim == 5:
            decoded = decoded.reshape(-1, *decoded.shape[-3:])
        decoded = decoded[:frames].to(images.device, images.dtype)
        if decoded.shape[1:] != seg.shape[1:]:
            decoded = torch.nn.functional.interpolate(
                decoded.movedim(-1, 1), size=seg.shape[1:3], mode="bilinear", align_corners=False).movedim(1, -1)
        rec = mc.recover(decoded, starts)
        if colour_match:
            rec = mc.match_colour(rec, seg.to(rec.device, rec.dtype))
        out = mc.splice(out, rec, a, fade)
        lines.append(f"Window {a}-{b} ({(b - a) / mc.FPS:.1f}s): slowed {b - a} -> {int(h.sum())} frames "
                     f"(max x{int(h.max())}), re-rendered {frames} frames at inject {inject}.")
    return out, "\n".join(lines), p
