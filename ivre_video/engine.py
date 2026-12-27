"""Training, evaluation and inference. All operations are local and explicit."""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

import torch

from . import __version__
from .contracts import ContractError, ModelConfig, validate_request
from .data_contract import load_manifest
from .dataset import ClipDataset
from .diffusion import Diffusion
from .model import VideoUNet, batch_conditions
from .video import write_y4m


def device_for(choice):
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise ContractError("CUDA requested but not available")
    if choice not in ("cpu", "cuda"):
        raise ContractError("supported devices: cpu, cuda, auto")
    return torch.device(choice)


def generator_for(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path, device):
    # Only load local, trusted checkpoints. weights_only avoids arbitrary pickled code.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("checkpoint_format") != 1:
        raise ContractError("unsupported checkpoint format")
    cfg = ModelConfig.from_dict(ckpt["config"])
    if type(ckpt.get("step")) is not int or ckpt["step"] < 1:
        raise ContractError("checkpoint has no completed training steps")
    model = VideoUNet(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    return ckpt, cfg, model


def atomic_save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    FD, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(FD)
    try:
        torch.save(obj, temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def load_split(manifest, root, cfg, split):
    records = load_manifest(manifest, root, cfg)
    selected = [r for r in records if r["split"] == split]
    if not selected:
        raise ContractError(f"no {split} records in manifest")
    return ClipDataset(selected, root, cfg)


def pack(dataset, indices, cfg, device):
    examples = [dataset[i] for i in indices]
    data = torch.stack([x[0] for x in examples]).to(device)
    conditions = batch_conditions([x[1] for x in examples], [x[2] for x in examples], cfg, device)
    return data, conditions


def train(cfg, manifest, root, out, *, steps, batch_size, lr, seed, device,
          save_every=0, resume=None):
    if out.exists():
        raise ContractError("checkpoint output already exists; choose a fresh path")
    data = load_split(manifest, root, cfg, "train")
    # Fingerprint manifest bytes, not clip contents; keep dataset snapshots immutable.
    settings = {"seed": seed, "batch_size": batch_size, "lr": lr,
                "manifest_sha256": sha256_file(manifest)}
    torch.manual_seed(seed)
    if resume is None:
        model = VideoUNet(cfg).to(device)
        start = 0
    else:
        ckpt, loaded_cfg, model = load_checkpoint(resume, device)
        if loaded_cfg != cfg or ckpt["train_settings"] != settings:
            raise ContractError("resume requires identical config, seed, batch size, lr and manifest bytes")
        start = ckpt["step"]
    if steps <= start:
        raise ContractError("--steps is total target steps and must exceed checkpoint step")
    diffusion = Diffusion(cfg.diffusion_steps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    if resume is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    model.train()
    last_loss = None
    for step in range(start + 1, steps + 1):
        # Step-local RNG makes the sample stream reproducible on resume.
        rng = random.Random(seed + step)
        indices = [rng.randrange(len(data)) for _ in range(batch_size)]
        clean, conditions = pack(data, indices, cfg, device)
        generator = generator_for(device, seed + step)
        optimizer.zero_grad(set_to_none=True)
        loss = diffusion.loss(model, clean, conditions, generator=generator,
                              condition_dropout=cfg.condition_dropout)
        if not torch.isfinite(loss).item():
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        if step == 1 or step == steps or step % 50 == 0:
            print(json.dumps({"step": step, "noise_mse": last_loss}), file=sys.stderr)
        if step == steps or (save_every and step % save_every == 0):
            atomic_save(out, {
                "checkpoint_format": 1, "package_version": __version__, "config": cfg.to_dict(),
                "step": step, "train_settings": settings, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "last_noise_mse": last_loss,
            })
    return {"status": "completed", "checkpoint": str(out), "training_steps": steps,
            "train_clips": len(data), "last_noise_mse": last_loss,
            "parameters": sum(p.numel() for p in model.parameters()), "device": str(device)}


@torch.no_grad()
def evaluate(checkpoint, manifest, root, *, split, batch_size, repeats, seed, device):
    ckpt, cfg, model = load_checkpoint(checkpoint, device)
    data = load_split(manifest, root, cfg, split)
    model.eval()
    diffusion = Diffusion(cfg.diffusion_steps).to(device)
    generator = generator_for(device, seed)
    total, count = 0.0, 0
    for _ in range(repeats):
        for start in range(0, len(data), batch_size):
            indices = range(start, min(start + batch_size, len(data)))
            clean, conditions = pack(data, indices, cfg, device)
            mse = diffusion.loss(model, clean, conditions, generator=generator)
            if not torch.isfinite(mse).item():
                raise RuntimeError("nonfinite evaluation loss")
            total += float(mse.cpu()) * len(indices)
            count += len(indices)
    return {"status": "completed", "metric": "conditional_noise_mse", "value": total / count,
            "split": split, "clips": len(data), "repeats": repeats, "clip_evaluations": count,
            "seed": seed, "batch_size": batch_size, "training_steps": ckpt["step"],
            "checkpoint_sha256": sha256_file(checkpoint),
            "manifest_sha256": sha256_file(manifest), "device": str(device)}


@torch.no_grad()
def generate(checkpoint, request, out_dir, *, device):
    """Produce one actual sampled video and JSON result; no calls to other services."""
    if out_dir.exists():
        raise ContractError("output directory already exists; choose a fresh path")
    ckpt, cfg, model = load_checkpoint(checkpoint, device)
    req = validate_request(request, cfg)
    model.eval()
    diffusion = Diffusion(cfg.diffusion_steps).to(device)
    conditions = batch_conditions([req["prompt"]], [req["brand"]], cfg, device)
    video = diffusion.sample(
        model, conditions, (1, 3, cfg.frames, cfg.height, cfg.width),
        steps=req["sampler_steps"], guidance=float(req["guidance_scale"]),
        generator=generator_for(device, req["seed"]))
    if not torch.isfinite(video).all().item():
        raise RuntimeError("nonfinite sampled video")
    frames = video[0].permute(1, 2, 3, 0).add(1).mul(127.5).round().clamp(0, 255).to(torch.uint8).cpu()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", dir=out_dir.parent))
    try:
        artifact = staging / "video.y4m"
        count = write_y4m(artifact, (bytes(f.flatten().tolist()) for f in frames),
                          cfg.width, cfg.height, cfg.fps)
        if count != cfg.frames:
            raise RuntimeError("wrong number of rendered frames")
        result = {
            "schema_version": 1, "request_id": req["request_id"], "status": "completed",
            "model_version": __version__, "checkpoint_sha256": sha256_file(checkpoint),
            "training_steps": ckpt["step"], "seed": req["seed"], "sampler": "ddim_eta0",
            "sampler_steps": req["sampler_steps"], "guidance_scale": float(req["guidance_scale"]),
            "brand_id": req["brand"]["brand_id"], "width": cfg.width, "height": cfg.height,
            "frames": cfg.frames, "fps": cfg.fps, "duration_seconds": cfg.frames / cfg.fps,
            "artifact": {"path": "video.y4m", "media_type": "video/x-yuv4mpeg",
                         "sha256": sha256_file(artifact), "bytes": artifact.stat().st_size},
            "quality_status": "research_unverified", "device": str(device),
        }
        (staging / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if out_dir.exists():
            raise ContractError("output directory appeared during generation")
        staging.rename(out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return result
