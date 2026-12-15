"""Muse Motion Refine nodes. [2026-11-03]"""
import comfy.samplers
import torch

from . import motion_core as mc
from . import motion_refine as mr

CATEGORY = "Muse Collective/Motion Refine"
SENSITIVITIES = ["low", "medium", "high"]


def _report(p):
    i = p["info"]
    wins = ", ".join(f"{a}-{b}" for a, b in p["windows"]) or "none"
    return (f"{i['frames']} frames; threshold {i['threshold']}, peak {i['peak']}; "
            f"fast frames {i['fast_frames']}; stretched length {int(p['holds'].sum())}; windows {wins}")


class MuseMotionMap:
    """Find the fast bursts in a clip and plan how much to slow each frame."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "sensitivity": (SENSITIVITIES, {"default": "medium", "tooltip": "How readily motion counts as fast. Low only catches big bursts."}),
            "max_hold": ("INT", {"default": 4, "min": 2, "max": 6, "tooltip": "Most a fast frame is slowed (4 = up to 4x)."}),
            "protect_start": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "Frames at the start left untouched."}),
            "protect_end": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "Frames at the end left untouched."}),
        }}

    RETURN_TYPES = ("MUSE_MOTION_PLAN", "IMAGE", "STRING")
    RETURN_NAMES = ("motion_plan", "motion_strip", "report")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, images, sensitivity, max_hold, protect_start, protect_end):
        p = mr.plan(images, sensitivity, max_hold, protect_start, protect_end)
        return (p, mc.heat_strip(p["speed"], p["holds"]), _report(p))


class MuseTimeStretch:
    """Repeat each frame by its planned hold (the slowed copy), padded to H3's frame grid."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "motion_plan": ("MUSE_MOTION_PLAN",)},
                "optional": {"audio": ("AUDIO",)}}

    RETURN_TYPES = ("IMAGE", "AUDIO", "MUSE_MOTION_PLAN", "INT")
    RETURN_NAMES = ("stretched", "stretched_audio", "motion_plan", "frame_count")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, images, motion_plan, audio=None):
        holds = motion_plan["holds"]
        if int(holds.numel()) != int(images.shape[0]):
            raise ValueError("The motion plan was made for a clip with a different frame count.")
        stretched, starts = mc.stretch_frames(images, holds)
        padded, _ = mc.pad_to_grid(stretched)
        out_audio = None
        if audio is not None:
            wav = mc.stretch_audio(audio["waveform"], int(audio["sample_rate"]), holds, 0, int(padded.shape[0]))
            out_audio = {"waveform": wav, "sample_rate": int(audio["sample_rate"])}
        return (padded, out_audio, dict(motion_plan, starts=starts), int(padded.shape[0]))


class MuseMotionRecover:
    """Back to normal speed: keep one frame per source frame from a stretched clip."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "motion_plan": ("MUSE_MOTION_PLAN",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, images, motion_plan):
        starts = motion_plan.get("starts")
        if starts is None:
            starts = torch.cumsum(motion_plan["holds"], 0) - motion_plan["holds"]
        return (mc.recover(images, starts),)


class MuseMotionRefine:
    """All in one: find fast bursts, re-render each as a slowed copy, put it back at
    normal speed. Audio and frame count are unchanged."""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "vae": ("VAE",),
                "sampler": ("SAMPLER",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 8, "min": 2, "max": 100, "tooltip": "The full schedule; only the last `inject` part runs."}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "inject": ("FLOAT", {"default": 0.5, "min": 0.2, "max": 0.9, "step": 0.01, "tooltip": "How much is re-rendered. Lower keeps more of the original; higher fixes more but can change the motion."}),
                "sensitivity": (SENSITIVITIES, {"default": "medium"}),
                "max_hold": ("INT", {"default": 4, "min": 2, "max": 6}),
                "protect_start": ("INT", {"default": 0, "min": 0, "max": 4096}),
                "protect_end": ("INT", {"default": 0, "min": 0, "max": 4096}),
                "max_frames": ("INT", {"default": 362, "min": 56, "max": 900, "tooltip": "Longest slowed window rendered at once (H3 is trained up to 362)."}),
                "colour_match": ("BOOLEAN", {"default": True}),
            },
            "optional": {"audio": ("AUDIO",), "audio_vae": ("VAE",), "motion_plan": ("MUSE_MOTION_PLAN",)},
        }

    RETURN_TYPES = ("IMAGE", "STRING", "IMAGE")
    RETURN_NAMES = ("images", "report", "motion_strip")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, images, model, positive, vae, sampler, seed, steps, scheduler, inject,
            sensitivity, max_hold, protect_start, protect_end, max_frames, colour_match,
            audio=None, audio_vae=None, motion_plan=None):
        out, report, p = mr.refine_clip(
            images, model, positive, vae, sampler, seed, steps, scheduler,
            audio=audio, audio_vae=audio_vae, inject=inject, sensitivity=sensitivity,
            max_hold=max_hold, protect_start=protect_start, protect_end=protect_end,
            max_frames=max_frames, colour_match=colour_match, motion_plan=motion_plan)
        return (out, report, mc.heat_strip(p["speed"], p["holds"]))


NODE_CLASS_MAPPINGS = {
    "MuseMotionMap": MuseMotionMap,
    "MuseTimeStretch": MuseTimeStretch,
    "MuseMotionRecover": MuseMotionRecover,
    "MuseMotionRefine": MuseMotionRefine,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MuseMotionMap": "Muse Motion Map",
    "MuseTimeStretch": "Muse Time Stretch",
    "MuseMotionRecover": "Muse Motion Recover",
    "MuseMotionRefine": "Muse Motion Refine",
}
