# hot3d_L: H/O labels with the front margin of each segment extended to 10 steps

Data for the KSC2026 supplementary experiment (segment-length comparison, E1-L / E2-L). Clips, instructions and rules are the same as in `hot3d_340`; **only the front margin of each manipulation segment is extended from 2 steps (0.4 s) to 10 steps (2 s).**

> The images contain original HOT3D frames, so they are kept in a private repository and follow the dataset license.

## Contents

| File | Description |
|---|---|
| `hot3d_L/hot3d_O.json` | Object-centric labels (O), 6-D |
| `hot3d_L/hot3d_Hnogrip.json` | Wrist-centric labels (H), 6-D |
| `images_L.zip` | 6,807 images (undistorted + upright), `images/<clip>/step_XXX.jpg` (private HF repo) |
| `instructions_340.csv` | Per-clip instructions (identical to `hot3d_340`; in the GitHub repo: `data/hot3d_instructions.csv`) |

## Usage

The image paths in the JSON files are `data/hot3d_L/<clip>/step_XXX.jpg` (**separate from the existing `data/hot3d/`**).
Unzip `images_L.zip` and place the contents of `images/` under `LAPA/data/hot3d_L/`. Do not mix them with the `hot3d_340` images.

## Differences from hot3d_340

| | hot3d_340 | hot3d_L |
|---|---|---|
| Front margin | 2 steps | 10 steps (as many as possible if there are fewer frames before frame 0) |
| Clips | 340 | 340 (same clips, same 10 excluded clips) |
| Steps | 6,043 | **6,807** (+764) |
| Clips with added steps | - | 128 (clips whose segment starts after frame 0). The other 212 clips (62%) start at frame 0 and cannot be extended, so they are identical. |

## Where the data is

- Labels and README (public): https://huggingface.co/datasets/capstone-vlavla2/hot3d_L
- Images (private, access required): https://huggingface.co/datasets/capstone-vlavla2/hot3d_L_images
