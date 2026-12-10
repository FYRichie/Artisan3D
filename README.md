# Artisan3D: Reconstructing 3D Indoor Scenes with Agents that Disambiguate Geometry, Materials, and Lighting

<p align="center">
  <img src="assets/teaser.webp" alt="Artisan3D teaser" width="100%">
</p>

<p align="center">
  Yu Fu<sup>1</sup> · Mohana Kannan Ravikumar<sup>1</sup> · Tanishq Singh Rathore<sup>1</sup> ·
  Sunghyun Cho<sup>2</sup> · Ravi Ramamoorthi<sup>1</sup> · Manmohan Chandraker<sup>1</sup><br>
  <sup>1</sup>University of California, San Diego &nbsp; <sup>2</sup>POSTECH
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.14445"><img src="https://img.shields.io/badge/arXiv-2612.14445-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv 2612.14445"></a>
  <a href="https://fyrichie.github.io/Artisan3D/"><img src="https://img.shields.io/badge/Project-Page-1f6feb.svg" alt="Project page"></a>
</p>

This is the official implementation of the paper
[*Artisan3D: Reconstructing 3D Indoor Scenes with Agents that Disambiguate Geometry, Materials, and
Lighting*](https://arxiv.org/abs/2612.14445).

Artisan3D reconstructs an indoor scene from a set of images as a 3D scene with decomposed
geometry, materials, and lighting. A planner dispatches five stage agents (object 3D, background,
transformation, texture, lighting), one at a time. Each agent works in Blender with its tools and
skills. After every stage call, a separate verification module compares the scene with every
input view, and the planner decides which stage to dispatch next.

## News

- **2026-12**: The paper is on [arXiv](https://arxiv.org/abs/2612.14445), and the code is released.

## Setup

Requirements: Linux (kernel 5.13 or newer, for the Landlock sandbox), an NVIDIA GPU with a
CUDA 12.8-capable driver, conda, git, and the [Claude Code](https://claude.com/claude-code) CLI,
logged in.

Tested on Ubuntu 24.04 with NVIDIA RTX A6000 (48 GB).

### 1. Environment

```bash
git clone --recursive https://github.com/FYRichie/Artisan3D.git
cd Artisan3D
bash setup.sh
conda activate artisan3d
```

`setup.sh` fetches the submodules under `third_party/`, applies `third_party/patches/`, creates
the conda environment `artisan3d`, and builds the compiled dependencies (nvdiffrast, pytorch3d,
kaolin, gsplat, CuMesh, o-voxel, FlexGEMM). It ends with an import check.

### 2. Download weights

Six of the models are gated on Hugging Face. Before downloading, open each of these pages, log
in, and request access (accept the licence):

- SAM 3: https://huggingface.co/facebook/sam3
- SAM 3D Objects: https://huggingface.co/facebook/sam-3d-objects
- VGGT-Omega: https://huggingface.co/facebook/VGGT-Omega
- DINOv3: https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
- RMBG-2.0: https://huggingface.co/briaai/RMBG-2.0
- FLUX.1 Fill: https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev

RMBG-2.0 and FLUX.1 Fill grant access at once. The four Meta models are approved by their
owner, which can take some time. Then create an access token for the same account
(https://huggingface.co/settings/tokens) and run:

```bash
HF_TOKEN=hf_... python download_checkpoints.py
```

The script downloads every model below (about 80 GB in total), each to where the code reads it:

| Model | Used for | Source | Access |
|---|---|---|---|
| SAM 3 | object masks | [facebook/sam3](https://huggingface.co/facebook/sam3) | gated |
| SAM 3D Objects | object meshes | [facebook/sam-3d-objects](https://huggingface.co/facebook/sam-3d-objects) | gated |
| MoGe | depth for SAM 3D Objects | [Ruicheng/moge-vitl](https://huggingface.co/Ruicheng/moge-vitl) | open |
| VGGT-Omega | camera poses and depth of the input views | [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) | gated |
| MoGe-2 | metric scale of the scene | [Ruicheng/moge-2-vitl](https://huggingface.co/Ruicheng/moge-2-vitl) | open |
| MASt3R | image matches for the initial object poses | [naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric) | open |
| MVInverse | inverse rendering of the input views | [maddog241/mvinverse](https://huggingface.co/maddog241/mvinverse) | open |
| TRELLIS.2 | object materials | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) | open |
| DINOv3 | image encoder of TRELLIS.2 | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | gated |
| RMBG-2.0 | background removal in TRELLIS.2 | [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) | gated |
| FLUX.1 Fill | filling the unseen parts of room-part textures | [black-forest-labs/FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | gated |
| DPI | prior for the outdoor environment map | [Google Drive](https://drive.google.com/uc?id=1lFdi3NQL8MJOAUZxYVmesPxGpMYqkbW-), from [LinjieLyu/DPI](https://github.com/LinjieLyu/DPI) | open |

```bash
python download_checkpoints.py --list              # what is present and where each one goes
python download_checkpoints.py --only sam3,mast3r  # some of them
```

A model already in place is skipped, so the script can be run again after a failure. A gated
model whose access is not granted yet fails with the page to visit, and the others still download.

### 3. Blender and material exemplars

- **Blender 5.1.** Install it and set `blender_bin` in `config.yaml` to the executable
  (default `~/blender-5.1.0-linux-x64/blender`).
- **Material exemplars.** `exemplars/material/download.sh` fetches the procedural materials the
  texture agent starts from (about 3 minutes, needs Blender).

## Run

A run is a Claude Code session started by `claude_run.sh`. The script prepares the run's input,
then starts Claude Code with the Artisan3D plugin under a sandbox: the session can read only the
repository, the run's directory, and the environment, so the agents never see the dataset, the
held-out views, or the config file.

**1. Fill in `config.yaml`.** It is the only place a run is configured.

| Setting | Default | Meaning |
|---|---|---|
| `output_dir` | required | the run's directory, outside the repository. Everything the run writes goes here |
| `data_root` | required | the folder that holds the scenes, outside the repository and the run's directory |
| `scene` | required | the scene: `<data_root>/<scene>/` is a folder of images (jpg or png), and they are the only input. Camera poses and depth are estimated by VGGT-Omega and scaled to metres by MoGe-2 |
| `frames` | all | the frames to reconstruct from, for example `[0, 10, 20]`. A frame's index is its image's position in the folder, sorted by file name, from 0 |
| `heldout` | none | the frames held out as test views |
| `heldout_dir` | none | where the held-out views are written; required with `heldout`, and outside everything the session can read |
| `skip_stages` | none | stages to disable, of `object_3d`, `background`, `transformation`, `texture`, `lighting` |
| `gpus` | `"0"` | the GPUs of the run (`CUDA_VISIBLE_DEVICES`) |
| `blender_bin` | `~/blender-5.1.0-linux-x64/blender` | the Blender executable |
| `quality_floor_psnr`, `quality_floor_ssim`, `quality_floor_lpips` | `16`, `0.4`, `0.45` | photometric floors over the input views that the run must reach before the planner may stop. An empty value removes that floor |
| `stage_minutes` | `object_3d: 60`, `background: 30`, `transformation_per_object: 10`, `texture_per_unit: 10`, `lighting: 30`, `lighting_per_light_source: 10` | the time limit of one stage call, in minutes. Transformation gets its number for every object, texture for every object and room part, and lighting its base plus the per-source number for every light source |
| `stop_gate` | `true` | `false` lets the planner stop without the completeness and floor checks |
| `judge_model`, `judge_effort` | `sonnet`, `low` | the model that describes, view by view, where a render differs from its image |

The model code is read from `third_party/` and the weights from where `download_checkpoints.py`
puts them; neither is configurable.

No path needs editing in the repository: `claude_run.sh` fills in where the repository is, the
active environment's Python, and the run's directory each time it starts. To see the settings a
run starts with:

```bash
python artisan3d/config.py --settings config.yaml
```

**2. Start the run.**

```bash
conda activate artisan3d
./claude_run.sh                 # or: ./claude_run.sh path/to/another_config.yaml
```

This prepares the input in `output_dir` (once) and opens the Claude Code session. In the session,
type:

```
/artisan3d:reconstruct
```

The planner then dispatches the stage agents to reconstruct a photorealistic indoor scene, until
every enabled stage is complete and the photometric floors are met. Starting again with the same
config continues that run (add `--resume` to pick up its conversation).

**Output.** A run's directory holds the reconstruction and its measurements:

```
<output_dir>/
├── input.json            the input views, camera poses, the enabled stages
├── input_prep/           the prepared images, depth and normal maps
├── object_3d/            one mesh and pose per object (instances.json)
├── background/           the room (room.obj, parts.json, openings.json)
├── texture/<unit>/       material maps per object and per room part
├── lighting/             environment map, sun, light sources (lighting.json)
└── verification/         the geometric and photometric readings of every stage call
```

## Export to Blender

`export_blend.py` writes a finished run as one Blender file that can be opened, rendered and
edited on its own:

```bash
python export_blend.py                                   # the run of config.yaml
python export_blend.py path/to/another_config.yaml
python export_blend.py /path/to/run --out room.blend     # any run directory
```

| Argument | Default | Meaning |
|---|---|---|
| first argument | `config.yaml` | a config file, whose `output_dir` is the run and whose `blender_bin` is the Blender used, or a run directory (Blender is then `$BLENDER_BIN`, else `~/blender-5.1.0-linux-x64/blender`) |
| `--out FILE` | `<run directory>/scene.blend` | the Blender file to write |

The file holds four collections:

| Collection | Contents |
|---|---|
| `cameras` | the input views, posed, with their field of view |
| `room` | the room parts, with their material maps |
| `objects` | the objects at their poses, with their material maps |
| `lights` | the sun, and a light portal over each window (a sampling hint for Cycles; it emits and blocks no light) |

Every image is packed into the file: the material maps (albedo, roughness, metallic, normal, and
transparency for objects), the environment map, and the emission maps of the light sources. The
file therefore does not depend on the run's directory. The input points and the outlines of the
openings are left out.

## Codebase structure

```
Artisan3D/
├── setup.sh                 builds the environment
├── download_checkpoints.py  downloads the model checkpoints
├── export_blend.py          exports a run as one Blender file
├── requirements.txt
├── config.yaml              the settings of a run
├── claude_run.sh            starts a run
├── artisan3d/               the Claude Code plugin
│   ├── config.py            reads config.yaml
│   ├── prepare_run.py       prepares a run's input
│   ├── agents/              the planner and the five stage agents
│   ├── skills/              stage skills: the workflow of one stage, loaded with every call of it
│   ├── skill_cases/         case skills: one ambiguous observation each, the explanations that
│   │                        fit it, and the test that tells them apart
│   ├── tools/               the tools the agents call, by stage, plus shared ones
│   ├── forkable/            example scripts an agent copies into its run and edits
│   ├── lib/                 shared code: run files, meshes, textures, lighting, the Mitsuba
│   │                        scene, model calls, the input loader
│   ├── verification/        completeness per stage, the geometric and photometric readings,
│   │                        the judge
│   ├── hooks/               the rules of a run, enforced outside the agents: the command guard,
│   │                        stage dispatch, time limits, the stop check
│   ├── blender_headless/    headless Blender with the Blender MCP server
│   └── settings.json, .mcp.json, .claude-plugin/    the plugin's configuration
├── exemplars/               procedural material exemplars
└── third_party/             model and library code as submodules, and patches/
```

A **tool** is code an agent calls. A **skill** is a text file an agent reads. **Verification** is
a separate module that the agents cannot change, so no agent judges its own work.

## Citation

```bibtex
@article{artisan3d,
  title   = {Artisan3D: Reconstructing 3D Indoor Scenes with Agents that
             Disambiguate Geometry, Materials, and Lighting},
  author  = {Fu, Yu and Ravikumar, Mohana Kannan and Rathore, Tanishq Singh and
             Cho, Sunghyun and Ramamoorthi, Ravi and Chandraker, Manmohan},
  journal = {arXiv preprint arXiv:2612.14445},
  year    = {2026}
}
```
