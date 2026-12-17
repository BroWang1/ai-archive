"""Run from repository root with python -m unittest discover -s tests -v."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from tac_vla import TactileFusion, Touch
from tac_vla.cli import CAMERAS, read_batch


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        self.net = TactileFusion(24)
        self.h = torch.randn(3, 5, 24)
        self.x = Touch(
            torch.randn(3, 16, 3),
            torch.ones(3, 16, dtype=torch.bool),
            torch.ones(3, dtype=torch.bool),
            torch.tensor([0.0, 55.0, 100.0]),
        )

    def test_matches_gate_equation(self):
        e = self.net.encode(self.x)
        y, g = self.net(self.h, e, return_gate=True)
        z = e.z[:, None, :].expand_as(self.h)
        ref = torch.sigmoid(self.net.gate(torch.cat([self.h, z], -1)))
        torch.testing.assert_close(g, ref)
        torch.testing.assert_close(y, self.h + ref * z)
        self.assertTrue(torch.all((g > 0) & (g < 1)))
        self.assertFalse(torch.equal(g[:, 0], g[:, 1]))

    def test_off_and_fixed_fusion(self):
        e = self.net.encode(self.x)
        self.assertTrue(torch.equal(self.net(self.h, None), self.h))
        self.assertTrue(torch.equal(self.net(self.h, e, "off"), self.h))
        torch.testing.assert_close(self.net(self.h, e, "add"), self.h + e.z[:, None])

    def test_point_order_invariance(self):
        p = torch.randperm(16)
        b = replace(self.x, xyz=self.x.xyz[:, p], mask=self.x.mask[:, p])
        torch.testing.assert_close(self.net.encode(b).z, self.net.encode(self.x).z)

    def test_padding_and_nonfinite_points(self):
        bad = torch.cat(
            (
                torch.full((3, 1, 3), float("nan")),
                torch.full((3, 1, 3), float("inf")),
                torch.randn(3, 1, 3),
            ),
            1,
        )
        mask = torch.tensor([[True, True, False]]).expand(3, -1)
        b = replace(
            self.x, xyz=torch.cat([self.x.xyz, bad], 1), mask=torch.cat([self.x.mask, mask], 1)
        )
        e = self.net.encode(b)
        torch.testing.assert_close(e.z, self.net.encode(self.x).z)
        self.net(self.h, e).sum().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in self.net.parameters()))

    def test_future_stale_and_invalid_time(self):
        b = replace(self.x, age_ms=torch.tensor([-1.0, 100.01, float("nan")]))
        y, g = self.net(self.h, self.net.encode(b), return_gate=True)
        self.assertTrue(torch.equal(y, self.h))
        self.assertFalse(g.any())

    def test_mixed_missing_examples_and_gradients(self):
        xyz = self.x.xyz.clone().requires_grad_()
        b = replace(self.x, xyz=xyz, valid=torch.tensor([True, False, True]))
        fused = self.net(self.h, self.net.encode(b))
        self.assertTrue(torch.equal(self.h[1], fused[1]))
        self.assertFalse(torch.equal(self.h[0], fused[0]))
        fused.square().mean().backward()
        self.assertEqual(xyz.grad[1].abs().sum().item(), 0)
        for grad in (
            xyz.grad[0],
            self.net.gate.weight.grad,
            self.net.encoder.point[0].weight.grad,
        ):
            self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)

    def test_empty_cloud_and_observed_no_contact(self):
        b = replace(
            self.x,
            xyz=self.x.xyz[:, :0],
            mask=self.x.mask[:, :0],
            valid=torch.tensor([True, True, False]),
            no_contact=torch.tensor([True, False, True]),
        )
        e = self.net.encode(b)
        self.assertEqual(e.valid.tolist(), [True, False, False])
        self.net(self.h, e).sum().backward()
        self.assertTrue(self.net.encoder.no_contact.grad.abs().sum() > 0)

    def test_all_padding(self):
        b = replace(self.x, mask=torch.zeros_like(self.x.mask))
        self.assertTrue(torch.equal(self.net(self.h, self.net.encode(b)), self.h))

    def test_dtype_and_singleton(self):
        h = self.h[:, :1].bfloat16()
        out = self.net(h, self.net.encode(self.x))
        self.assertEqual(out.dtype, h.dtype)
        self.assertEqual(out.shape, h.shape)

    def test_wrong_shapes_and_mode(self):
        with self.assertRaises(ValueError):
            self.net.encode(replace(self.x, mask=self.x.mask.float()))
        with self.assertRaises(ValueError):
            self.net(self.h[:1], self.net.encode(self.x))
        with self.assertRaises(ValueError):
            self.net.encode(replace(self.x, xyz=self.x.xyz[:, :, :2]))
        with self.assertRaises(ValueError):
            self.net(self.h, None, "unknown")

    def test_default_expert_width(self):
        net = TactileFusion(width=1024)
        h = torch.randn(1, 50, 1024)
        frame = Touch(
            torch.randn(1, 128, 3),
            torch.ones(1, 128, dtype=torch.bool),
            torch.tensor([True]),
            torch.tensor([5.0]),
        )
        y, g = net(h, net.encode(frame), return_gate=True)
        self.assertEqual(y.shape, h.shape)
        self.assertEqual(g.shape, h.shape)
        self.assertTrue(torch.isfinite(y).all())

    def test_prepared_batch_io(self):
        fields = {
            "state": torch.zeros(1, 6),
            "tokenized_prompt": torch.ones(1, 7, dtype=torch.long),
            "tokenized_prompt_mask": torch.ones(1, 7, dtype=torch.bool),
            "actions": torch.zeros(1, 4, 6),
            "touch.xyz": self.x.xyz[:1],
            "touch.mask": self.x.mask[:1],
            "touch.valid": self.x.valid[:1],
            "touch.age_ms": self.x.age_ms[:1],
        }
        for key in CAMERAS:
            fields["images." + key] = torch.zeros(1, 3, 224, 224)
            fields["image_masks." + key] = torch.ones(1, dtype=torch.bool)
        cfg = SimpleNamespace(action_dim=6, action_horizon=4)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "batch.safetensors"
            save_file(fields, str(path))
            obs, frame, actions = read_batch(path, cfg, training=True)
            self.assertEqual(len(obs.images), 3)
            self.assertTrue(frame.usable(100).all())
            self.assertEqual(actions.shape, (1, 4, 6))
            fields["actions"][0, 0, 0] = float("nan")
            save_file(fields, str(path))
            with self.assertRaises(ValueError):
                read_batch(path, cfg, training=True)


if __name__ == "__main__":
    unittest.main()
