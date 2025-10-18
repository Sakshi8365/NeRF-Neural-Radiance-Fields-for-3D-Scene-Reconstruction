NeRF (Neural Radiance Fields) — Starter Project

Overview
This repo is a hands-on starter for building and understanding NeRF:

- Minimal PyTorch NeRF trainer that can overfit a tiny synthetic scene quickly on CPU.
- Export the learned field into a small voxel volume (RGB + density) for quick viewing.
- Simple Three.js viewer scaffold to interactively orbit around a volume.

What you can do next

- Replace the synthetic data with your own photos by running COLMAP to estimate camera poses.
- Scale up model capacity, sampling, and training steps to reach photorealistic results.
- Swap the simple volume viewer with a shader-based real-time raymarcher (already scaffolded).
- Integrate with nerfstudio or tiny-cuda-nn to accelerate and benchmark.

Project structure

- src/nerf: Core NeRF pieces (positional encoding, MLP, ray sampling/rendering, synthetic data).
- src/train.py: Minimal training loop on a toy scene.
- src/export_volume.py: Samples the trained MLP onto a 3D grid and writes raw arrays for the web viewer.
- tests/: Tiny sanity tests (no heavy deps) to validate math utilities.
- viewer/: Static Three.js viewer scaffolding. Serves as a place to drop exported volumes.
- scripts/: Convenience PowerShell helpers.

Quick start (Windows PowerShell)

1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies (CPU by default)

```powershell
pip install -r requirements.txt
```

Optional: If you have an NVIDIA GPU and want CUDA acceleration, pick the matching command from PyTorch’s Get Started page:
https://pytorch.org/get-started/locally/

3. Run a tiny synthetic training (fast, CPU-safe)

```powershell
python -m src.train --iters 400 --width 64 --height 64 --n-samples 64 --batch-rays 1024
```

This prints training loss and saves a couple of rendered images to out/.

4. Export a small volume for the web viewer

```powershell
python -m src.export_volume --ckpt out/ckpt.pt --res 64 --aabb -1 1 -1 1 -1 1 --out viewer/public/volume
```

This writes raw 3D textures and a meta JSON to viewer/public/volume/.

5. Open the viewer

```powershell
cd viewer
python -m http.server 8000
```

Then browse to http://localhost:8000 to orbit around the exported volume.

Using your own video/photos (ffmpeg + COLMAP)

1. Capture a short video circling the object/scene. Extract frames at ~2–5 fps.
2. One command prep (requires ffmpeg + COLMAP installed on PATH):

```powershell
# Edit the paths in the VS Code task or run directly
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\prepare_dataset.ps1 -Video data\my_scene\input.mp4 -OutDir data\my_scene -Fps 2
```

This will:

- Extract frames to `data/my_scene/images` using ffmpeg
- Run COLMAP (feature extraction, matching, mapping)
- Convert the model to TXT and write `transforms_train.json`

3. Train with the prepared dataset:

```powershell
.\.venv\Scripts\python.exe -m src.train --dataset blender --data "data\my_scene" --iters 2000 --batch-rays 2048 --n-samples 64 --n-samples-fine 64
```

4. Export and view as before.

Why this starter?

- Focused, readable code so you can learn without wading through a giant codebase.
- Clean seams for swapping in faster backends (tiny-cuda-nn) or feature additions (coarse/fine sampling, importance resampling, distortion loss, occupancy grids, etc.).

Troubleshooting

- Torch install issues on Windows: ensure you’re using a recent Python version (3.10–3.12). Try CPU wheels first; install CUDA wheels only after confirming your CUDA toolkit/driver.
- If viewer shows a gray screen: check the browser console and ensure volume_meta.json and raw files are in viewer/public/volume.

License
MIT
