# Muse Motion Refine

A Muse Collective node pack for ComfyUI that fixes smeared fast motion in MiniMax H3 video.

H3 stores four video frames in one latent token, so a very fast movement (a spin, a flip, a
sword swing) needs four different poses in a token that can only hold about one, and it
smears. Motion Refine finds those fast moments, re-renders each one as a slowed-down copy of
itself (fast frames repeated, so the model has more frames for the movement), then keeps one
frame per original frame so the clip is back at normal speed.

## Nodes (Muse Collective → Motion Refine)

- **Muse Motion Refine** – all in one: images, model, conditioning, VAE, sampler → refined images.
  Optional audio + audio VAE (the audio is slowed with the frames to guide mouths and timing;
  the clip's own audio is never changed). Frame count never changes.
- **Muse Motion Map** – finds the fast bursts: a plan, a motion strip picture, a report.
- **Muse Time Stretch** – repeats frames by the plan (and slows audio to match), padded to
  H3's 17k+5 frame grid.
- **Muse Motion Recover** – back to normal speed: one frame per original frame.

## Settings

- **Sensitivity** low / medium / high: how readily motion counts as fast. Steady fast motion
  (an orbit) is not treated as a burst.
- **Strength (inject)**: how much of the schedule is re-run, 0.5 by default. Lower keeps more of
  the original; higher fixes more but can change the movement.
- **Max slow-down**: 4x by default.
- **Protect start / end**: frames left as rendered (chunk joins).
- **Max frames**: longest slowed window rendered at once (H3 is trained up to 362).

Only the fast windows are re-rendered (each plus a few calm frames to cross-fade), so a calm
clip costs nothing.

## Director

The Muse Director's **Optional Extras → Motion refine** switch runs this on every finished
chunk.

## How it works (our implementation)

- Motion is measured on small greyscale frames after removing whole-frame camera shifts, and
  averaged over four frames (one latent token).
- A frame is fast when it is above the clip's own high quantile, an absolute floor and a multiple
  of the clip's median motion. Holds scale 2..max with speed, short gaps inside a burst are
  bridged, and holds change by at most one between neighbours.
- Audio is slowed with a smooth time map, not by repeating samples.

© Muse Collective. Our own code; the method follows the publicly described "time-smear"
approach for H3 (MatlowAI's Motion Lab documentation); none of its code is used.
