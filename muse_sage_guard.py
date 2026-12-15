"""[2026-11-30] SageAttention 32-bit guard for long H3 renders (model-local, no global patch).

Andy: Reference chunk 2 at 2 MP Two-Stage came out as coloured confetti from Stage 2 step 1, every time (chunk 1 fine,
1.5 MP fine, Music Video fine). Cause, proven on the GPU: H3 hands attention q/k/v as views into one (tokens, 3 x 7168)
qkv buffer, so each token sits 21,504 values after the one before. SageAttention works out positions in that buffer with
32-bit numbers: past 2**32 / 21,504 = 199,728 tokens the last tokens read the wrong memory (measured: 199,000 tokens ok,
200,500 tokens 113 % wrong). Chunk 2 here (328 frames at 2 MP) is about 201,000+. Both H3's own attention path and
KJNodes' MiniMax Low VRAM Attention hand SageAttention these views.

Fix: while the Director samples, an attention override gives SageAttention its own compact copy of q/k/v - only when
a tensor reaches past the safe range (2**31 positions), so ordinary renders are untouched. It is installed only when
ComfyUI's attention is SageAttention and the model has no attention of its own (int8 models that ask for Comfy Kitchen
attention keep it; that path makes its own compact copies and was tested fine at 215k tokens).
"""
import logging

log = logging.getLogger(__name__)
SAFE = 2 ** 31


def _span(t):
    try:
        return 1 + sum((int(s) - 1) * abs(int(st)) for s, st in zip(t.shape, t.stride()) if int(s) > 0)
    except Exception:
        return 0


def _compact(args):
    if len(args) < 3:
        return args, False
    qkv = list(args[:3])
    changed = False
    for i, t in enumerate(qkv):
        if hasattr(t, "stride") and _span(t) >= SAFE and not t.is_contiguous():
            qkv[i] = t.contiguous()
            changed = True
    return (tuple(qkv) + tuple(args[3:])) if changed else args, changed


def _sage_is_global():
    try:
        import comfy.ldm.modules.attention as attention
        return getattr(attention.optimized_attention, "__name__", "") in ("attention_sage", "attention3_sage")
    except Exception:
        return False


def _has_own_attention(model):
    try:
        for block in model.get_model_object("diffusion_model").blocks:
            fn = getattr(getattr(getattr(block, "attn", None), "comfy_attention", None), "function", None)
            if fn is not None:
                return True
    except Exception:
        pass
    return False


def make_override(existing=None):
    state = {"logged": False}

    def guard(func, *args, **kwargs):
        args, changed = _compact(args)
        if changed and not state["logged"]:
            state["logged"] = True
            log.info("[Muse Sage guard] Long render: SageAttention given compact q/k/v copies (past the 32-bit safe range).")
        if existing is not None:
            return existing(func, *args, **kwargs)
        return func(*args, **kwargs)

    guard._muse_sage_guard = True
    return guard


def guard_guider(guider):
    """[2026-11-30] The same guard on a guider just before SamplerCustomAdvanced runs (called from _execute_comfy_node,
    so every sampling path is covered: render, Stage 2, Regenerate 2K, Section Retake, Fix in place, Video Editor, Seed
    Hunt refine). The guider gets its own options copy; the model patcher is not changed."""
    patcher = getattr(guider, "model_patcher", None)
    options = getattr(guider, "model_options", None)
    if patcher is None or not isinstance(options, dict) or not _sage_is_global() or _has_own_attention(patcher):
        return
    topts = options.get("transformer_options") or {}
    existing = topts.get("optimized_attention_override")
    if getattr(existing, "_muse_sage_guard", False):
        return
    guider.model_options = dict(options, transformer_options=dict(topts, optimized_attention_override=make_override(existing)))


def install(model):
    """Returns a clone of `model` with the guard on, or `model` unchanged when it isn't needed."""
    if model is None or not _sage_is_global() or _has_own_attention(model):
        return model
    options = (model.model_options or {}).get("transformer_options") or {}
    existing = options.get("optimized_attention_override")
    if getattr(existing, "_muse_sage_guard", False):
        return model
    m = model.clone()
    topts = dict(m.model_options.get("transformer_options") or {})
    topts["optimized_attention_override"] = make_override(existing)
    m.model_options["transformer_options"] = topts
    return m
