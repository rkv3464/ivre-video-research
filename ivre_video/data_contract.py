"""Offline validation of canonical frame sequences; no ML imports."""
from pathlib import Path

from .contracts import ContractError, ModelConfig, parse_json, validate_record


def safe_child(root: Path, relative: str) -> Path:
    root = root.resolve()
    child = (root / relative).resolve()
    if child == root or not child.is_relative_to(root):
        raise ContractError(f"path escapes dataset root: {relative}")
    return child


def read_ppm(path: Path, width: int, height: int) -> bytes:
    # Deliberately canonical P6 only: no comments or alternate whitespace.
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    size = 3 * width * height
    try:
        with path.open("rb") as f:
            if f.read(len(header)) != header:
                raise ContractError(f"{path}: wrong P6 header/dimensions")
            data = f.read(size + 1)
            if len(data) != size:
                raise ContractError(f"{path}: wrong RGB byte count")
    except OSError as exc:
        raise ContractError(f"{path}: {exc}") from exc
    return data


def frame_paths(root: Path, record: dict) -> list[Path]:
    folder = safe_child(root, record["frames_dir"])
    if not folder.is_dir():
        raise ContractError(f"missing frame directory: {folder}")
    expected = [f"{i:06d}.ppm" for i in range(record["frame_count"])]
    actual = sorted(p.name for p in folder.iterdir())
    if actual != expected:
        raise ContractError(f"{folder}: require exactly consecutive canonical frame files")
    paths = [safe_child(root, f"{record['frames_dir']}/{name}") for name in expected]
    if any(not p.is_file() for p in paths) or len(set(paths)) != len(paths):
        raise ContractError(f"{folder}: invalid or aliased frame files")
    return paths


def load_manifest(path: Path, root: Path, cfg: ModelConfig, *, verify_frames=True) -> list[dict]:
    root = root.resolve()
    if not root.is_dir():
        raise ContractError(f"dataset root not found: {root}")
    records, ids, groups, directories = [], set(), {}, set()
    try:
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = validate_record(parse_json(line), cfg)
                    cid, group, split = rec["clip_id"], rec["source_group"], rec["split"]
                    if cid in ids:
                        raise ContractError(f"duplicate clip_id: {cid}")
                    if group in groups and groups[group] != split:
                        raise ContractError(f"source_group {group} crosses splits")
                    directory = safe_child(root, rec["frames_dir"])
                    if directory in directories:
                        raise ContractError("duplicate resolved frame directory")
                    paths = frame_paths(root, rec)
                    if verify_frames:
                        for p in paths:
                            read_ppm(p, cfg.width, cfg.height)
                    ids.add(cid)
                    groups[group] = split
                    directories.add(directory)
                    records.append(rec)
                except (ContractError, OSError, RuntimeError) as exc:
                    raise ContractError(f"{path}:{line_no}: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise ContractError(f"{path}: {exc}") from exc
    if not records:
        raise ContractError("manifest is empty")
    return records


def split_counts(records):
    return {split: sum(r["split"] == split for r in records) for split in ("train", "val", "test")}
