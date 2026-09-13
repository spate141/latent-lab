# Marigold V2 Light Studio

Turn one ordinary photograph into an interactive, geometry-aware virtual lighting studio using
[Marigold V2](https://github.com/huawei-bayerlab/marigold-v2). The application estimates the
orientation and base color of every visible surface, then lets you move and reshape a virtual light
without rerunning the model.

## The use case

Most photo editors change brightness or color uniformly. Light Studio uses the estimated scene
geometry, so surfaces facing the virtual light become brighter while surfaces facing away become
darker. It is a fast way to explore how a product, room, portrait, food photo, or creative image
might look under different lighting before reshooting it.

This can help:

- **Photographers** preview alternative lighting directions and color temperatures after a shoot.
- **Product sellers** create lighting variations for catalog and marketplace photographs.
- **Designers and content creators** produce dramatic thumbnail, social, and campaign treatments.
- **Game and 3D artists** inspect estimated surface normals and material color from references.
- **Students and researchers** turn dense computer-vision outputs into an understandable application.

The result is a **creative relighting preview**, not a physically calibrated reconstruction. A single
photograph does not reveal hidden geometry, and the renderer does not generate complete cast shadows.

## What the notebook demonstrates

- Local Marigold V2 inference with no hosted inference API
- Camera-space surface-normal estimation
- Approximate albedo estimation for separating surface color from illumination
- Geometry-aware diffuse lighting and controllable soft highlights
- Interactive controls for light position, temperature, intensity, ambient light, material
  roughness, photographic detail, and exposure
- Content-fingerprinted prediction caching, so a new image does not reuse stale scene layers
- Export of the current relight as PNG
- Export of an animated left-to-right light sweep as GIF

## How the application works

1. The **normals checkpoint** predicts a three-dimensional unit vector for every pixel. The vector
   describes which direction that visible surface faces.
2. The **albedo checkpoint** estimates the surface's underlying color with much of the original
   illumination removed.
3. The notebook combines those layers with a virtual directional light using diffuse shading and a
   controllable specular highlight.
4. Slider changes run only the lightweight NumPy renderer. The expensive model inference is not
   repeated.

## Tested target

| Component | Target |
|---|---|
| OS | Windows 11 + WSL2 (Ubuntu) or native Linux |
| Python | 3.10 exactly (upstream's `setup/setup_env.sh` pins it; 3.11+ is untested) |
| GPU | NVIDIA CUDA GPU with at least 17 GB VRAM at the default working size |
| Reference GPU | NVIDIA GeForce RTX 4090 (24 GB) |
| Default working size | Longest image side limited to 1024 px |
| PyTorch | 2.10.0 with CUDA 12.8 wheels, following the upstream environment |
| Model execution | Two sequential passes: normals, then albedo |
| Free disk space | About 80 GB for the checkpoints |

Marigold V2's upstream documentation reports approximately 17 GB of GPU memory for 1024²
inference and approximately 29 GB for 2048². Loading performs 4-bit quantization of the diffusion
transformer and can take a few minutes. Running the two modalities in separate processes releases
GPU memory between them.

## 1. Clone latent-lab

```bash
git clone https://github.com/spate141/latent-lab.git
cd latent-lab/marigold-v2
```

## 2. Install `uv`

If `uv` is not installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the shell if `uv` is not immediately available, then verify it:

```bash
uv --version
```

## 3. Clone Marigold V2

Keep the upstream source inside this notebook directory:

```bash
git clone --depth 1 \
  https://github.com/huawei-bayerlab/marigold-v2.git \
  _upstream/marigold-v2
```

The notebook will also clone this repository automatically if it is missing, but cloning it before
creating the environment allows `uv` to install Marigold V2 immediately.

## 4. Create the Python environment

```bash
uv python install 3.10
uv venv --python 3.10 .venv
source .venv/bin/activate
```

Confirm the interpreter:

```bash
python --version
# Expected: Python 3.10.x
```

## 5. Install PyTorch with CUDA

The upstream project currently pins PyTorch 2.10.0 and torchvision 0.25.0:

```bash
uv pip install \
  torch==2.10.0 \
  torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

Verify that PyTorch sees the GPU:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Runtime:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

If CUDA 12.8 is not appropriate for the machine, choose a compatible wheel from the
[official PyTorch installer](https://pytorch.org/get-started/locally/). The CUDA version printed by
`nvidia-smi` is the maximum supported by the driver and does not need to exactly match PyTorch's
bundled runtime.

> **WSL2 note:** install an NVIDIA Windows driver with WSL support. Do not install a second Linux
> display driver inside WSL.

## 6. Install Marigold V2 and Jupyter

```bash
uv pip install -e ./_upstream/marigold-v2 \
  jupyterlab \
  ipykernel \
  ipywidgets
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user \
  --name marigold-v2-light-studio \
  --display-name "Python (Marigold V2 Light Studio)"
```

Installing Marigold V2 after PyTorch keeps the CUDA build from step 5. The upstream package does
not declare `torch`, so the resolver leaves it alone and only pins `numpy` and `pillow` to
upstream's versions. Confirm with:

```bash
python -c "import torch; print(torch.__version__)"
# Expected: 2.10.0+cu128
```

## 7. Launch the notebook

```bash
jupyter lab marigold_v2_light_studio.ipynb
```

Select **Python (Marigold V2 Light Studio)** in the kernel picker, then run the notebook from top
to bottom.

## First-run model download

The notebook calls the official Marigold V2 asset downloader with `--skip-datasets`. It downloads
roughly **75 GB**, so allow for about 80 GB free and a long first run:

| Source | Size | Contents |
|---|---|---|
| `Qwen/Qwen-Image-Edit-2509` | ~58 GB | The frozen backbone: transformer, VAE, and the text encoder |
| `huawei-bayerlab/marigold-v2-0` | ~17 GB | All released Marigold V2 adapters, including normals and albedo, plus the precomputed prompt embeddings |

The full backbone snapshot is fetched, so the 7B text encoder is downloaded even though inference
never loads it: the precomputed prompt embeddings replace it at runtime.

The download is resumable and skips files already present. Later sessions reuse the files under
`_upstream/marigold-v2/assets/checkpoints/`. Point `DEPTH_ASSETS_DIR` at another location to share
one copy between projects.

No training or evaluation datasets are downloaded.

## Usage

The notebook defaults to the upstream `squirrel.jpg` example because fur is a useful test of the
model's fine-edge predictions. To use another photograph, change this line in the **Choose one
photograph** cell:

```python
INPUT_IMAGE = Path('/path/to/your/photo.jpg')
```

The image is resized proportionally only if its longest side exceeds `MAX_SIDE`:

```python
MAX_SIDE = 1024
```

Then run the remaining cells. After normals and albedo have been generated, use the Light Studio
sliders:

| Control | Effect |
|---|---|
| Left ↔ right | Moves the virtual key light horizontally |
| Elevation | Moves the light above or below the camera axis |
| Intensity | Changes the strength of the directional light |
| Ambient | Controls the minimum illumination in shadow-facing regions |
| Kelvin | Changes the light from warm tungsten to cool daylight |
| Exposure | Brightens or darkens the complete result |
| Specular | Controls highlight strength |
| Roughness | Changes highlights from tight to broad |
| Photo detail | Restores bounded texture and contrast from the source photograph |

Slider changes do not rerun Marigold V2.

## Output files

Generated files are stored under:

```text
outputs/light_studio/
├── input/
│   └── scene_<image fingerprint>.png
├── normals/
│   └── images/predictions_npy/scene_<image fingerprint>.npy
├── albedo/
│   └── images/predictions_npy/scene_<image fingerprint>.npy
├── relit.png
└── light_sweep.gif
```

Predictions are cached using a fingerprint of the working image. Changing the image creates a new
cache entry. If `SEED` or another inference setting changes while the image remains identical, call:

```python
run_modality('normals', force=True)
run_modality('albedo', force=True)
```

## Recommended photographs

Light Studio works best when:

- The subject and major surfaces are clearly visible
- The photograph is reasonably sharp
- Materials are mostly diffuse rather than mirrored or transparent
- The original lighting is not severely clipped or completely black

Useful examples include products, furniture, food, portraits, pets, façades, and room interiors.

## Interpretation and limitations

- Normal and albedo predictions are estimates from one RGB image, not measured scene data.
- Hidden geometry cannot be reconstructed from a single view.
- The renderer models local surface response but not complete scene visibility, so it does not
  create physically correct cast shadows.
- Mirrors, glass, emissive signs, metallic objects, and strongly glossy materials may look
  implausible.
- The albedo prediction can retain some original illumination or remove real texture.
- Do not use the output for architectural, forensic, safety-critical, or scientific lighting
  measurements.

## Troubleshooting

### CUDA out of memory

Reduce the working resolution in the configuration cell:

```python
MAX_SIDE = 768
```

Restart the kernel to release stale GPU allocations, close other GPU-heavy programs, and ensure
that only one notebook kernel is running.

### `torch.cuda.is_available()` is `False`

1. Run `nvidia-smi` inside WSL or Linux.
2. Confirm that the selected Jupyter kernel is **Python (Marigold V2 Light Studio)**.
3. Confirm that the environment contains a CUDA-enabled PyTorch wheel:

   ```bash
   python -c "import torch; print(torch.__version__, torch.version.cuda)"
   ```

4. Reinstall the compatible CUDA wheel if `torch.version.cuda` prints `None`.

### Missing Marigold packages

The notebook is using the wrong kernel or the editable installation did not complete:

```bash
source .venv/bin/activate
uv pip install -e ./_upstream/marigold-v2
python -c "import marigoldv2; print('import ok')"
```

Restart Jupyter and select the Light Studio kernel.

### Interrupted model download

Run the asset-download cell again. The official downloader resumes partial downloads and skips
completed files.

### The relighting looks inverted

The notebook automatically flips the normal map when its dominant visible surfaces point away
from the camera. Highly unusual scenes can still confuse this heuristic. Inspect the displayed
normal map and, if necessary, manually negate the loaded normals:

```python
normals = -normals
```

### Widgets do not appear

Make sure `ipywidgets` is installed in the selected kernel, then restart JupyterLab:

```bash
uv pip install --upgrade ipywidgets jupyterlab
```

## Licenses

- The notebook code follows the MIT License of `latent-lab`.
- Marigold V2 code and released weights are Apache-2.0.
- Qwen-Image-Edit-2509 and any user-provided images retain their own licenses and usage terms.

