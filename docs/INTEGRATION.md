# IVRE integration contract (v1)

**Standalone and offline.** This contract is for a future, explicitly authorized IVRE skill/worker; it does not touch any current application. There is no hosted endpoint, account, UI, portal, publish operation or service connection. There is no trained or quality-certified model in this bundle.

## Process boundary

Worker invokes a trusted program with an argument vector, not shell-interpolated strings:

```text
python -m ivre_video infer
  --checkpoint /trusted/registry/selected.pt
  --request /isolated/job/request.json
  --out-dir /isolated/job/new-result
  --device cuda
```

The worker owns checkpoint selection, filesystem paths, GPU assignment, request validation, authorization, moderation, retries and job IDs. Never accept client-supplied executable paths or checkpoint paths. Use a fresh isolated output directory (must not exist), local trusted checkpoint, and request file. Treat user prompts and metadata as data, not commands. No network calls occur in the implementation.

Request object example (baseline config):

```json
{
  "schema_version": 1,
  "request_id": "job-123",
  "prompt": "Luxury ceramic bottle, slow orbit, window light",
  "brand": {
    "brand_id": "example-brand",
    "style": "Minimal luxury, warm neutrals, soft shadow",
    "palette": ["#E7DCC8", "#282522", "#B88F61"]
  },
  "seed": 42,
  "guidance_scale": 3.0,
  "sampler_steps": 50
}
```

No optional or unknown keys. All schemas are in `schemas/` with local relative references. The runtime validator is authoritative: UTF-8 byte budgets and sampler-step maximum depend on the checkpoint config. Prompt/style may not be blank. Seed is an unsigned 32-bit integer, guidance is finite 0–12, steps are 2 through diffusion_steps. Config is read from checkpoint; request cannot override geometry/FPS/duration. Brand ID is tracked for audit, not a learned identity. Palette order matters. No negative prompts, image/logo upload, reference asset, duration override or content guarantee in v1. Do not put confidential information into unapproved datasets or logs.

## Output

On success, the output directory contains:

- `video.y4m`: sampled video, uncompressed YUV444 (BT.601 limited range), constant FPS, no audio.
- `result.json`: same success object printed to stdout; see `schemas/generation-result.schema.json`. It includes request_id, model_version, checkpoint SHA-256, training steps, sampler parameters, geometry, duration in seconds, byte size and SHA-256 of the artifact, device, and `quality_status: research_unverified`.

A directory is staged beside the destination, and renamed only after writing both artifacts. No deliberate overwrite of pre-existing output. Use one isolated output directory per attempt; concurrency/race hardening belongs to the worker. For ingestion, verify result schema, matching request ID, allowed checkpoint digest, relative artifact path exactly `video.y4m`, bytes, SHA-256, declared geometry and content; inspect quality before making it available. A completed result is not publication approval.

### Process status

| Exit | stdout | stderr | Meaning |
|---|---|---|---|
| 0 | one JSON success object | training progress only, if applicable | Requested operation completed, artifact quality not certified |
| 2 | none (normally) | JSON `status:error, code:invalid_input, message` | Reject or fix contract input; argparse usage errors are plain text |
| 1 | none | JSON `status:error, code:runtime_error, message` | Runtime, dependency, checkpoint, IO or compute failure |

A terminated process or system crash may not emit JSON; monitor exit state and impose timeout/resource bounds. Engine functions may raise exceptions, and are not a service. Do not automatically retry invalid inputs. For recoverable resource errors, prefer smaller validated checkpoint/config or worker capacity after authorization. Clean stale staging artifacts belonging to the job after cancellation. Idempotency is handled by a future job registry; this code refuses an existing result directory rather than deduplicating jobs.

## Optional in-process integration

```python
from pathlib import Path
from ivre_video.engine import generate, device_for

result = generate(Path("/trusted/checkpoint.pt"), request_dict,
                  Path("/isolated/job/new-result"), device=device_for("cuda"))
```

There is also `validate-request --config ... --request ...` for dependency-free preflight using matching config. The inference function always validates again against the actual checkpoint.

## Future worker controls

- Isolate processing, audit job state, enforce quotas/VRAM, timeout and cancellation; no network access required for v1.
- Keep prompt/brand/license records private; store job metadata and model lineage subject to retention policy.
- Validate client identity and authorized campaign/brand; reject requests for unauthorized logos or likenesses, deceptive representations, restricted content, and sensitive personal information. The model does not implement moderation.
- Only allow registry-approved checkpoint artifacts; never deserialize uploaded checkpoints from untrusted parties. The loader uses `weights_only=True` but that does not guarantee safety against denial of service or malformed tensors.
- Transcode locally to desired delivery codec only with authorization and an available encoder. Add exact supplied logo/text as a separate rights-approved deterministic compositing stage in the future; model itself does not guarantee accurate typography.
- Run human and automated evaluation gates before any customer delivery. Keep generated artifact and metadata internal until campaign approval. This release provides no endpoint or production SLO.
