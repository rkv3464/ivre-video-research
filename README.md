# IVRE Video Research — v0.1.0

An independent, MIT-licensed research implementation of a **trainable text- and brand-conditioned video diffusion model**. It is neither the IVRE portal nor an integration with any existing project. No Wan, Seedance, hosted video model, pretrained checkpoint, API wrapper, slideshow, or image-sequence interpolation is used.

**Status: untrained, source-only research prototype. This is not a professional video generator.** No model weights, checkpoints, real datasets, or generated video samples are included. Model quality, training convergence, GPU memory and throughput have not been measured. The code intends to support trainable video diffusion, but model execution has not yet been verified.

**Latest recorded test run (2026-12-27): 25 discovered; 20 passed, 5 PyTorch-dependent tests skipped, 0 failures or errors.** PyTorch was unavailable. The five skips include forward/backward passes, conditioning and temporal behavior, sampling, checkpoint resume, evaluation and end-to-end generation. No tests were rerun for this release preparation. See [the recorded test report](docs/TEST_REPORT.md). A successful future inference result would mean that the sampler wrote an artifact, not that its appearance is usable.

## Architecture

| Component | Implemented baseline |
|---|---|
| Input | Caption + brand style description + ordered palette of 1–5 RGB colors |
| Text | Separate prompt and style byte-token streams with trainable token/position/type embeddings |
| Brand | MLP of normalized palette RGB values and explicit presence masks; style stream is distinct |
| Video | Pixel tensor B × 3 × T × H × W, normalized to [-1,1] |
| Denoiser | Two-level spatial-downsample 3D U-Net with temporal convolutions, timestep FiLM, skip connections and space-time-to-condition cross-attention |
| Objective | Predict sampled Gaussian noise under a cosine forward diffusion schedule |
| Sampling | Joint unconditional/conditional classifier-free guidance; deterministic DDIM (eta=0) |
| Intended output (not runtime-verified) | One multi-frame YUV4MPEG2 video, plus versioned JSON metadata and SHA-256 |
| Default | 8 frames, 96×64, 8 fps: one second; 1,000 diffusion timesteps |
| Compute | Float32 CPU or CUDA, no automatic downloads, no external inference runtime |

The prompt encoder is learned **from scratch** with the denoiser, not a language model. Brand ID is a tracking label, never an embedding lookup: conditioning is via palette and style. This supports experiments with unseen brand descriptions, but generalization is unproven. No logo fidelity or exact text rendering is promised. See [architecture](docs/ARCHITECTURE.md) for equations and scaling.

## Requirements

- Python 3.10+ and a compatible **already installed** PyTorch 2.5–2.x build for model operations.
- Contract checks, schema parsing, canonical frame IO and video writing use only Python's standard library.
- CPU is intended for tiny smoke tests; CUDA is recommended for learning experiments. Neither CUDA nor CPU model performance was tested in the delivery environment.
- Optional pre-existing FFmpeg for converting licensed footage and transcoding Y4M to MP4. FFmpeg is not used for generation and is not required for the code's artifact format.

Run from the repository root, no installation needed if required packages are already present:

```sh
python -m ivre_video --help
python -m unittest discover -s tests -v
```

The model tests skip if PyTorch is absent. A skipped test is not a pass. A compatible runtime and all 25 tests without skips are required before claiming pipeline validation. [TEST_REPORT.md](docs/TEST_REPORT.md) records historical results; no tests were executed during public-release preparation.

## Tiny offline plumbing test (not a quality experiment)

The script creates local synthetic squares to exercise the file format, conditioning and the pipeline. Those fixtures are deliberately unlike marketing footage. They are not included as video data in the distribution.

```sh
python scripts/make_smoke_data.py --out runs/smoke-data
python -m ivre_video validate --config configs/smoke.json \
  --manifest runs/smoke-data/manifest.jsonl --data-root runs/smoke-data
python -m ivre_video validate-request --config configs/smoke.json \
  --request runs/smoke-data/request.json
```

If an appropriate PyTorch runtime is already installed:

```sh
python -m ivre_video train --config configs/smoke.json \
  --manifest runs/smoke-data/manifest.jsonl --data-root runs/smoke-data \
  --steps 2 --device cpu --out runs/smoke.pt
python -m ivre_video evaluate --checkpoint runs/smoke.pt \
  --manifest runs/smoke-data/manifest.jsonl --data-root runs/smoke-data --device cpu
python -m ivre_video infer --checkpoint runs/smoke.pt \
  --request runs/smoke-data/request.json --device cpu --out-dir runs/smoke-result
```

If this unverified pipeline runs successfully, the generated result after two steps is expected to be noise or poor toy output. The commands requiring PyTorch were **not executed in any recorded test run**. Output paths must be new. The synthetic fixture script refuses to overwrite a pre-existing directory.

## Train on reviewed local data

1. Review and document footage-specific commercial and ML training rights, consent, and source groups.
2. Prepare clips at exactly the chosen config's FPS, frame count and dimensions; store each clip as canonical ordered PPM frames. [DATA.md](docs/DATA.md) defines the format and preparation workflow.
3. Write a JSONL manifest and use `validate`. `examples/manifest.jsonl` is intentionally **invalid** until its placeholder rights and frame data are replaced.
4. Run a small GPU experiment; verify the dataset, loss behavior, held-out samples and human quality before expanding.

```sh
python -m ivre_video validate --config configs/baseline.json \
  --manifest /your/reviewed/manifest.jsonl --data-root /your/reviewed/data
python -m ivre_video train --config configs/baseline.json \
  --manifest /your/reviewed/manifest.jsonl --data-root /your/reviewed/data \
  --steps 1000 --batch-size 1 --lr 0.0001 --seed 42 --device cuda \
  --save-every 100 --out runs/pilot.pt
python -m ivre_video evaluate --checkpoint runs/pilot.pt \
  --manifest /your/reviewed/manifest.jsonl --data-root /your/reviewed/data \
  --split val --repeats 3 --device cuda
python -m ivre_video infer --checkpoint runs/pilot.pt \
  --request examples/request.json --out-dir runs/demo-result --device cuda
```

Resume into a **different** checkpoint path using the same config, seed, batch size, learning rate and manifest bytes; `--steps` is the total target count.

```sh
python -m ivre_video train --config configs/baseline.json \
  --manifest /your/reviewed/manifest.jsonl --data-root /your/reviewed/data \
  --resume runs/pilot.pt --steps 2000 --batch-size 1 --lr 0.0001 --seed 42 \
  --device cuda --save-every 100 --out runs/pilot-continued.pt
```

Model checkpoints hold model/optimizer tensors, config, completed step and training settings. Do not load untrusted files; no pretraining weights are supplied. Keep frame contents immutable across resume: only manifest bytes are fingerprinted, not all assets.

The Y4M file is an uncompressed constant-FPS silent video, not an MP4. If an authorized local system has FFmpeg, an optional offline transcode is:

```sh
ffmpeg -i runs/demo-result/video.y4m -c:v libx264 -pix_fmt yuv420p -movflags +faststart runs/demo-result/video.mp4
```

## IVRE later

The integration boundary is `infer --checkpoint ... --request ... --out-dir ...`. A future IVRE worker can invoke a local process, validate requests, and ingest the emitted artifact/metadata without importing the model into the portal. Python callers can use `ivre_video.engine.generate`. No integration, server, account, deployment, authentication, publication, or portal changes have been carried out. See [INTEGRATION.md](docs/INTEGRATION.md) and `schemas/`.

## Repository

- `ivre_video/`: contracts, local frame loader, model, diffusion, train/eval/infer engine, CLI, native video writer.
- `configs/`: baseline and tiny smoke settings.
- `schemas/`: JSON Schema 2020-12 contracts (runtime additionally validates constraints).
- `examples/`: valid inference request and deliberately incomplete rights manifest.
- `scripts/`: local synthetic fixture generator.
- `tests/`: standard-library tests plus conditional CPU PyTorch tests.
- `docs/`: architecture, licensed data, integration, evaluation/scale and test report.

The [MIT license](LICENSE) applies to the source and accompanying documentation, not to third-party dependencies, footage, trademarks, future weights or outputs. Refer to [third-party notices](THIRD_PARTY_NOTICES.md) before distributing dependencies or media. No claim of affiliation or ownership of IVRE branding is made by this repository name.
