"""Generate tiny synthetic moving-square *test fixtures* locally, not training data for quality."""
from pathlib import Path
import argparse
import json


def make_data(root: Path):
    root.mkdir(parents=True, exist_ok=False)
    records = []
    for index, split in enumerate(("train", "train", "val", "test")):
        cid = f"synthetic-{index}"
        folder = root / "clips" / cid
        folder.mkdir(parents=True)
        color = (220, 35, 20) if index % 2 == 0 else (20, 60, 220)
        for t in range(2):
            pixels = bytearray(8 * 8 * 3)
            for y in range(2, 5):
                for x in range(1+t, 4+t):
                    i = 3 * (y * 8 + x)
                    pixels[i:i+3] = bytes(color)
            (folder / f"{t:06d}.ppm").write_bytes(b"P6\n8 8\n255\n" + pixels)
        name = "red" if index % 2 == 0 else "blue"
        records.append({
            "schema_version": 1, "clip_id": cid, "source_group": cid, "split": split,
            "frames_dir": f"clips/{cid}", "frame_count": 2, "width": 8, "height": 8, "fps": 4,
            "prompt": f"{name} square moves right",
            "brand": {"brand_id": f"toy-{name}", "style": f"{name} plain graphic",
                      "palette": ["#" + "".join(f"{c:02X}" for c in color)]},
            "rights": {"source": "locally generated synthetic geometry", "license": "MIT fixture code",
                       "evidence_ref": "scripts/make_smoke_data.py", "training_allowed": True,
                       "commercial_use_allowed": True, "consent_reviewed": True}
        })
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    req = {
        "schema_version": 1, "request_id": "smoke", "prompt": records[0]["prompt"],
        "brand": records[0]["brand"], "seed": 42, "guidance_scale": 2.0, "sampler_steps": 4,
    }
    (root / "request.json").write_text(json.dumps(req, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    print(make_data(p.parse_args().out))
