"""Stable offline CLI. Validation/help are usable even without PyTorch."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .contracts import ContractError, ModelConfig, integer, number, read_json, validate_request
from .data_contract import load_manifest, split_counts


def parser():
    p = argparse.ArgumentParser(prog="ivre-video")
    sub = p.add_subparsers(dest="command", required=True)
    val = sub.add_parser("validate", help="validate JSONL manifest and canonical PPM frames")
    tr = sub.add_parser("train", help="train or resume a local diffusion checkpoint")
    for s in (val, tr):
        s.add_argument("--config", required=True, type=Path)
        s.add_argument("--manifest", required=True, type=Path)
        s.add_argument("--data-root", required=True, type=Path)
    tr.add_argument("--out", required=True, type=Path)
    tr.add_argument("--steps", required=True, type=int)
    tr.add_argument("--batch-size", type=int, default=1)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--save-every", type=int, default=0)
    tr.add_argument("--resume", type=Path)
    ev = sub.add_parser("evaluate", help="measure held-out conditional epsilon MSE")
    ev.add_argument("--checkpoint", required=True, type=Path)
    ev.add_argument("--manifest", required=True, type=Path)
    ev.add_argument("--data-root", required=True, type=Path)
    ev.add_argument("--split", choices=["val", "test"], default="val")
    ev.add_argument("--batch-size", type=int, default=1)
    ev.add_argument("--repeats", type=int, default=3)
    ev.add_argument("--seed", type=int, default=123)
    inf = sub.add_parser("infer", help="sample video from checkpoint + v1 generation request")
    inf.add_argument("--checkpoint", required=True, type=Path)
    inf.add_argument("--request", required=True, type=Path)
    inf.add_argument("--out-dir", required=True, type=Path)
    rq = sub.add_parser("validate-request", help="validate request without PyTorch")
    rq.add_argument("--config", required=True, type=Path)
    rq.add_argument("--request", required=True, type=Path)
    for s in (tr, ev, inf):
        s.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        cmd = args.command
        if cmd == "validate":
            cfg = ModelConfig.load(args.config)
            records = load_manifest(args.manifest, args.data_root, cfg)
            result = {"status": "valid", "clips": len(records), "splits": split_counts(records)}
        elif cmd == "validate-request":
            req = validate_request(read_json(args.request), ModelConfig.load(args.config))
            result = {"status": "valid", "request_id": req["request_id"]}
        else:
            # Lazy import permits all contract checks without third-party dependencies.
            from . import engine
            device = engine.device_for(args.device)
            if cmd == "train":
                integer(args.steps, 1, 100_000_000, "steps")
                integer(args.save_every, 0, 100_000_000, "save_every")
                integer(args.batch_size, 1, 128, "batch_size")
                integer(args.seed, 0, 2**32-1, "seed")
                number(args.lr, 1e-9, 1.0, "lr")
                result = engine.train(ModelConfig.load(args.config), args.manifest, args.data_root,
                                      args.out, steps=args.steps, batch_size=args.batch_size,
                                      lr=args.lr, seed=args.seed, device=device,
                                      save_every=args.save_every, resume=args.resume)
            elif cmd == "evaluate":
                integer(args.batch_size, 1, 128, "batch_size")
                integer(args.repeats, 1, 1000, "repeats")
                integer(args.seed, 0, 2**32-1, "seed")
                result = engine.evaluate(args.checkpoint, args.manifest, args.data_root,
                                         split=args.split, batch_size=args.batch_size,
                                         repeats=args.repeats, seed=args.seed, device=device)
            else:
                result = engine.generate(args.checkpoint, read_json(args.request), args.out_dir, device=device)
        print(json.dumps(result, allow_nan=False))
        return 0
    except ContractError as exc:
        print(json.dumps({"status": "error", "code": "invalid_input", "message": str(exc)}), file=sys.stderr)
        return 2
    except Exception as exc:
        print(json.dumps({"status": "error", "code": "runtime_error", "message": str(exc)}), file=sys.stderr)
        return 1
