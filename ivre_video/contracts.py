"""Dependency-free, strict v1 manifest and request contracts."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    """A caller-supplied input failed contract validation."""


def object_keys(value: Any, required: set[str], where: str) -> dict:
    if not isinstance(value, dict):
        raise ContractError(f"{where}: expected an object")
    missing, extra = required - value.keys(), value.keys() - required
    if missing or extra:
        raise ContractError(f"{where}: missing={sorted(missing)}, unknown={sorted(extra)}")
    return value


def integer(value: Any, lo: int, hi: int, where: str) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise ContractError(f"{where}: expected integer in [{lo}, {hi}]")
    return value


def number(value: Any, lo: float, hi: float, where: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise ContractError(f"{where}: expected finite number in [{lo}, {hi}]")
    return float(value)


def string(value: Any, limit: int, where: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ContractError(f"{where}: expected nonblank string of at most {limit} characters")
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise ContractError(f"{where}: invalid Unicode") from exc
    return value


def identifier(value: Any, where: str) -> str:
    value = string(value, 100, where)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", value):
        raise ContractError(f"{where}: invalid identifier")
    return value


def unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(text: str):
    try:
        return json.loads(text, object_pairs_hook=unique_keys,
                          parse_constant=lambda x: (_ for _ in ()).throw(
                              ContractError(f"non-finite JSON constant: {x}")))
    except json.JSONDecodeError as exc:
        raise ContractError(f"invalid JSON: {exc}") from exc


def read_json(path: Path):
    try:
        return parse_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        raise ContractError(f"{path}: {exc}") from exc


@dataclass(frozen=True)
class ModelConfig:
    frames: int = 8
    height: int = 64
    width: int = 96
    fps: int = 8
    base_channels: int = 32
    context_dim: int = 64
    attention_heads: int = 4
    max_prompt_bytes: int = 192
    max_style_bytes: int = 128
    diffusion_steps: int = 1000
    condition_dropout: float = 0.15

    def __post_init__(self):
        for key, lo, hi in (
            ("frames", 2, 32), ("height", 8, 256), ("width", 8, 256),
            ("fps", 1, 60), ("base_channels", 8, 128), ("context_dim", 8, 256),
            ("attention_heads", 1, 16), ("max_prompt_bytes", 4, 512),
            ("max_style_bytes", 4, 512), ("diffusion_steps", 4, 4000),
        ):
            integer(getattr(self, key), lo, hi, f"config.{key}")
        if self.height % 4 or self.width % 4:
            raise ContractError("config: height and width must be multiples of 4")
        if self.base_channels % 8 or self.context_dim % self.attention_heads:
            raise ContractError("config: base_channels must be divisible by 8; context_dim by attention_heads")
        number(self.condition_dropout, 0.0, 1.0, "config.condition_dropout")
        if self.condition_dropout in (0, 1):
            raise ContractError("config.condition_dropout must be strictly between 0 and 1 for CFG")

    @classmethod
    def from_dict(cls, obj):
        return cls(**object_keys(obj, {f.name for f in fields(cls)}, "config"))

    @classmethod
    def load(cls, path: Path):
        return cls.from_dict(read_json(path))

    def to_dict(self):
        return asdict(self)


def check_text_budget(value, budget, where):
    string(value, budget, where)
    if len(value.encode("utf-8")) > budget:
        raise ContractError(f"{where}: exceeds {budget} UTF-8 bytes; shorten text")
    return value


def brand(value, cfg: ModelConfig) -> dict:
    obj = object_keys(value, {"brand_id", "style", "palette"}, "brand")
    identifier(obj["brand_id"], "brand.brand_id")
    check_text_budget(obj["style"], cfg.max_style_bytes, "brand.style")
    colors = obj["palette"]
    if not isinstance(colors, list) or not 1 <= len(colors) <= 5:
        raise ContractError("brand.palette: expected 1–5 RGB hex colors")
    for color in colors:
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ContractError("brand.palette: expected #RRGGBB")
    if len({c.lower() for c in colors}) != len(colors):
        raise ContractError("brand.palette: duplicate colors")
    return obj


def rights(value):
    obj = object_keys(value, {"source", "license", "evidence_ref", "training_allowed",
                              "commercial_use_allowed", "consent_reviewed"}, "rights")
    for key in ("source", "license", "evidence_ref"):
        string(obj[key], 1000, f"rights.{key}")
    for key in ("training_allowed", "commercial_use_allowed", "consent_reviewed"):
        if obj[key] is not True:
            raise ContractError(f"rights.{key}: affirmative review attestation required")
    return obj


def validate_record(value, cfg: ModelConfig) -> dict:
    obj = object_keys(value, {"schema_version", "clip_id", "source_group", "split", "frames_dir",
                              "frame_count", "width", "height", "fps", "prompt", "brand", "rights"}, "record")
    integer(obj["schema_version"], 1, 1, "schema_version")
    for key in ("clip_id", "source_group"):
        identifier(obj[key], key)
    if obj["split"] not in ("train", "val", "test"):
        raise ContractError("split: expected train, val or test")
    rel = string(obj["frames_dir"], 500, "frames_dir")
    # Canonical portable relative paths, no traversal or platform-specific separators.
    if (rel.startswith("/") or "\\" in rel or ":" in rel
            or any(p in ("", ".", "..") for p in rel.split("/"))):
        raise ContractError("frames_dir: expected safe relative POSIX path")
    for key, target in (("frame_count", cfg.frames), ("width", cfg.width),
                        ("height", cfg.height), ("fps", cfg.fps)):
        integer(obj[key], target, target, key)
    check_text_budget(obj["prompt"], cfg.max_prompt_bytes, "prompt")
    brand(obj["brand"], cfg)
    rights(obj["rights"])
    return obj


def validate_request(value, cfg: ModelConfig) -> dict:
    req = object_keys(value, {"schema_version", "request_id", "prompt", "brand",
                              "seed", "guidance_scale", "sampler_steps"}, "request")
    integer(req["schema_version"], 1, 1, "schema_version")
    identifier(req["request_id"], "request_id")
    check_text_budget(req["prompt"], cfg.max_prompt_bytes, "prompt")
    brand(req["brand"], cfg)
    integer(req["seed"], 0, 2**32 - 1, "seed")
    number(req["guidance_scale"], 0.0, 12.0, "guidance_scale")
    integer(req["sampler_steps"], 2, cfg.diffusion_steps, "sampler_steps")
    return req


def tokenize(text: str, budget: int) -> list[int]:
    # 0=PAD, 1=BOS, 2=EOS, 3..258=bytes. No silent truncation.
    data = text.encode("utf-8")
    if len(data) > budget:
        raise ContractError("text exceeds token budget")
    return [1, *(b + 3 for b in data), 2] + [0] * (budget - len(data))


def palette_features(colors: list[str]) -> list[float]:
    # Five ordered RGB entries (0..1) with explicit presence masks.
    result = []
    for i in range(5):
        if i < len(colors):
            result.extend([int(colors[i][j:j+2], 16) / 255.0 for j in (1, 3, 5)] + [1.0])
        else:
            result.extend([0.0, 0.0, 0.0, 0.0])
    return result
