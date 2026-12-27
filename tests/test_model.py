"""Only enabled if an existing, functional PyTorch installation is present."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from ivre_video.contracts import ModelConfig
    from ivre_video.diffusion import Diffusion
    from ivre_video.model import VideoUNet, batch_conditions
    from ivre_video.engine import train, evaluate, generate, load_checkpoint, sha256_file
    from scripts.make_smoke_data import make_data


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.cfg = ModelConfig.load(Path(__file__).resolve().parents[1] / "configs/smoke.json")
        self.device = torch.device("cpu")
        self.model = VideoUNet(self.cfg)
        self.diffusion = Diffusion(self.cfg.diffusion_steps)
        self.brand = {"brand_id": "test", "style": "minimal", "palette": ["#FF0000"]}
        self.cond = batch_conditions(["moving square"], [self.brand], self.cfg, self.device)
        self.x = torch.randn(1, 3, 2, 8, 8)

    def test_shape_and_temporal_coupling(self):
        t = torch.tensor([3])
        y = self.model(self.x, t, *self.cond)
        self.assertEqual(y.shape, self.x.shape)
        other = self.x.clone()
        other[:, :, 0] += 1
        y2 = self.model(other, t, *self.cond)
        self.assertGreater(float((y[:, :, 1] - y2[:, :, 1]).abs().max()), 1e-6)

    def test_text_brand_palette_effect_and_null(self):
        t = torch.tensor([2])
        base = self.model(self.x, t, *self.cond)
        style = dict(self.brand, style="industrial")
        palette = dict(self.brand, palette=["#0000FF"])
        changed = [batch_conditions([p], [b], self.cfg, self.device)
                   for p,b in [("orbiting bottle", self.brand), ("moving square", style), ("moving square", palette)]]
        for conditions in changed:
            self.assertGreater(float((base - self.model(self.x,t,*conditions)).abs().max()), 1e-6)
        dropped = torch.ones(1, dtype=torch.bool)
        a = self.model(self.x, t, *self.cond, drop=dropped)
        b = self.model(self.x, t, *changed[-1], drop=dropped)
        torch.testing.assert_close(a, b)

    def test_gradient_and_parameter_update(self):
        optim = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        before = self.model.condition.palette[0].weight.detach().clone()
        loss = self.diffusion.loss(self.model, self.x, self.cond,
                                  generator=torch.Generator().manual_seed(42))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(self.model.condition.embedding.weight.grad.abs().sum()), 0)
        self.assertGreater(float(self.model.condition.palette[0].weight.grad.abs().sum()), 0)
        optim.step()
        self.assertFalse(torch.equal(before, self.model.condition.palette[0].weight))

    def test_forward_diffusion_and_seeded_ddim(self):
        t = torch.tensor([1])
        noise = torch.ones_like(self.x)
        a = self.diffusion.alpha_bar[1]
        torch.testing.assert_close(self.diffusion.q_sample(self.x,t,noise), a.sqrt()*self.x + (1-a).sqrt()*noise)
        self.model.eval()
        def sample():
            return self.diffusion.sample(self.model,self.cond,self.x.shape,steps=4,guidance=2,
                                         generator=torch.Generator().manual_seed(7))
        a, b = sample(), sample()
        torch.testing.assert_close(a,b)
        self.assertTrue(torch.isfinite(a).all())
        self.assertLessEqual(float(a.abs().max()), 1)

    def test_train_resume_evaluate_generate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            manifest = make_data(root)
            path = Path(tmp) / "first.pt"
            second = Path(tmp) / "resume.pt"
            kwargs = dict(batch_size=1, lr=1e-4, seed=42, device=self.device)
            train(self.cfg, manifest, root, path, steps=1, **kwargs)
            result = train(self.cfg, manifest, root, second, steps=2, resume=path, **kwargs)
            self.assertEqual(result["training_steps"], 2)
            ckpt, cfg, model = load_checkpoint(second, self.device)
            self.assertEqual(cfg, self.cfg)
            self.assertEqual(ckpt["step"], 2)
            metric = evaluate(second, manifest, root, split="val", batch_size=1,
                              repeats=1, seed=42, device=self.device)
            self.assertEqual(metric["clip_evaluations"], 1)
            self.assertTrue(metric["value"] >= 0)
            req = json.loads((root / "request.json").read_text())
            output = Path(tmp) / "generated"
            result = generate(second, req, output, device=self.device)
            self.assertEqual(result["quality_status"], "research_unverified")
            self.assertEqual(result["artifact"]["sha256"], sha256_file(output / "video.y4m"))
            self.assertEqual(json.loads((output / "result.json").read_text()), result)
            self.assertTrue((output / "video.y4m").read_bytes().startswith(b"YUV4MPEG2 W8 H8 F4:1"))


if __name__ == "__main__":
    unittest.main()
