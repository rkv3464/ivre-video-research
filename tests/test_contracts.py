import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ivre_video.cli import main
from ivre_video.contracts import (
    ContractError, ModelConfig, palette_features, parse_json, tokenize, validate_request,
)
from ivre_video.data_contract import load_manifest, read_ppm, split_counts
from ivre_video.video import rgb_to_yuv444, write_y4m
from scripts.make_smoke_data import make_data

ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "d"
        self.manifest = make_data(self.root)
        self.cfg_path = ROOT / "configs/smoke.json"
        self.cfg = ModelConfig.load(self.cfg_path)
        self.rows = [json.loads(line) for line in self.manifest.read_text().splitlines()]
        self.req = json.loads((self.root / "request.json").read_text())

    def rewrite(self):
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in self.rows))

    def test_valid_manifest_and_splits(self):
        rows = load_manifest(self.manifest, self.root, self.cfg)
        self.assertEqual(split_counts(rows), {"train": 2, "val": 1, "test": 1})

    def test_duplicate_clip(self):
        self.rows[-1]["clip_id"] = self.rows[0]["clip_id"]
        self.rewrite()
        with self.assertRaisesRegex(ContractError, "duplicate clip_id"):
            load_manifest(self.manifest, self.root, self.cfg)

    def test_source_leakage(self):
        self.rows[-1]["source_group"] = self.rows[0]["source_group"]
        self.rewrite()
        with self.assertRaisesRegex(ContractError, "crosses splits"):
            load_manifest(self.manifest, self.root, self.cfg)

    def test_directory_alias(self):
        self.rows[1]["frames_dir"] = self.rows[0]["frames_dir"]
        self.rewrite()
        with self.assertRaisesRegex(ContractError, "duplicate resolved"):
            load_manifest(self.manifest, self.root, self.cfg)

    def test_rights_fail_closed(self):
        self.rows[0]["rights"]["training_allowed"] = False
        self.rewrite()
        with self.assertRaisesRegex(ContractError, "affirmative review"):
            load_manifest(self.manifest, self.root, self.cfg)

    def test_traversal(self):
        self.rows[0]["frames_dir"] = "../outside"
        self.rewrite()
        with self.assertRaisesRegex(ContractError, "safe relative"):
            load_manifest(self.manifest, self.root, self.cfg)

    def test_symlink_escape(self):
        folder = self.root / self.rows[0]["frames_dir"]
        external = Path(self.tmp.name) / "outside.ppm"
        first = folder / "000000.ppm"
        first.rename(external)
        first.symlink_to(external)
        with self.assertRaisesRegex(ContractError, "escapes dataset root"):
            load_manifest(self.manifest, self.root, self.cfg)

    def test_bad_frame_size(self):
        first = self.root / self.rows[0]["frames_dir"] / "000000.ppm"
        first.write_bytes(first.read_bytes()[:-1])
        with self.assertRaisesRegex(ContractError, "wrong RGB byte count"):
            load_manifest(self.manifest, self.root, self.cfg)

    def test_missing_frame(self):
        (self.root / self.rows[0]["frames_dir"] / "000001.ppm").unlink()
        with self.assertRaisesRegex(ContractError, "consecutive"):
            load_manifest(self.manifest, self.root, self.cfg)

    def test_geometry_mismatch(self):
        self.rows[0]["fps"] = 5
        self.rewrite()
        with self.assertRaisesRegex(ContractError, "fps"):
            load_manifest(self.manifest, self.root, self.cfg)

    def test_config_validation(self):
        with self.assertRaises(ContractError):
            ModelConfig(height=9)
        with self.assertRaises(ContractError):
            ModelConfig(context_dim=17)
        with self.assertRaises(ContractError):
            ModelConfig(condition_dropout=0)
        self.assertEqual(ModelConfig.from_dict(self.cfg.to_dict()), self.cfg)
        ModelConfig.load(ROOT / "configs/baseline.json")

    def test_request_validation(self):
        self.assertEqual(validate_request(self.req, self.cfg), self.req)
        self.req["sampler_steps"] = 9
        with self.assertRaises(ContractError):
            validate_request(self.req, self.cfg)

    def test_request_unknown_and_boolean_seed(self):
        self.req["seed"] = True
        with self.assertRaises(ContractError):
            validate_request(self.req, self.cfg)
        self.req["seed"] = 42
        self.req["unexpected"] = 1
        with self.assertRaises(ContractError):
            validate_request(self.req, self.cfg)

    def test_brand_and_prompt_budget(self):
        self.req["brand"]["palette"] = ["#ff0000", "#FF0000"]
        with self.assertRaises(ContractError):
            validate_request(self.req, self.cfg)
        self.req["brand"]["palette"] = ["#FF0000"]
        self.req["prompt"] = "é" * 17
        with self.assertRaisesRegex(ContractError, "UTF-8"):
            validate_request(self.req, self.cfg)

    def test_strict_json(self):
        for data in ('{"a":1,"a":2}', '{"a":NaN}', '{broken'):
            with self.subTest(data=data), self.assertRaises(ContractError):
                parse_json(data)

    def test_tokenization_and_palette(self):
        self.assertEqual(tokenize("A", 4), [1, 68, 2, 0, 0, 0])
        self.assertEqual(tokenize("é", 2), [1, 198, 172, 2])
        with self.assertRaises(ContractError):
            tokenize("é", 1)
        self.assertEqual(palette_features(["#FF0080"]), [1., 0., 128/255, 1.] + [0.]*16)

    def test_cli_validate(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rc = main(["validate", "--config", str(self.cfg_path), "--manifest",
                       str(self.manifest), "--data-root", str(self.root)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(output.getvalue())["clips"], 4)

    def test_cli_reject_request(self):
        self.req["seed"] = -1
        path = self.root / "request.json"
        path.write_text(json.dumps(self.req))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = main(["validate-request", "--config", str(self.cfg_path), "--request", str(path)])
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(err.getvalue())["code"], "invalid_input")

    def test_examples_and_schemas_parse(self):
        cfg = ModelConfig.load(ROOT / "configs/baseline.json")
        validate_request(json.loads((ROOT / "examples/request.json").read_text()), cfg)
        for schema in (ROOT / "schemas").glob("*.json"):
            self.assertIn("$schema", parse_json(schema.read_text()))

    def test_y4m_output(self):
        black, white = bytes([0, 0, 0]), bytes([255, 255, 255])
        self.assertEqual(rgb_to_yuv444(black), (b"\x10", b"\x80", b"\x80"))
        self.assertEqual(rgb_to_yuv444(white), (b"\xeb", b"\x80", b"\x80"))
        path = self.root / "toy.y4m"
        self.assertEqual(write_y4m(path, [black, white], 1, 1, 4), 2)
        self.assertEqual(path.read_bytes(),
                         b"YUV4MPEG2 W1 H1 F4:1 Ip A1:1 C444\nFRAME\n\x10\x80\x80FRAME\n\xeb\x80\x80")


if __name__ == "__main__":
    unittest.main()
