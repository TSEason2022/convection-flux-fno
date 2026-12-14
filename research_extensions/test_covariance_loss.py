"""Independent numerical checks for the paired fluctuation-flux experiment."""
import unittest

import numpy as np
import torch

import fluctuating_flux as experiment
from supplemental_coarse_flux import run as parent


def covariance_by_pairs(physical):
    """Covariance as half the mean over all horizontal pairs (including ties)."""
    buoyancy = physical[:, :, 0]
    velocity = physical[:, :, 2]
    db = buoyancy[:, :, :, None, :] - buoyancy[:, :, None, :, :]
    du = velocity[:, :, :, None, :] - velocity[:, :, None, :, :]
    return 0.5 * (db * du).mean(axis=(2, 3, 4))


class TestPairedFluxObjective(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261116)
        shape = (2, 4, 4, 7, 3)
        self.pred = torch.from_numpy(rng.normal(size=shape))
        self.target = torch.from_numpy(rng.normal(size=shape))
        self.mean = torch.tensor([0.75, -0.1, 0.4, 2.0], dtype=torch.float64).reshape(1, 1, 4, 1, 1)
        self.std = torch.tensor([0.2, 0.4, 0.6, 0.1], dtype=torch.float64).reshape(1, 1, 4, 1, 1)
        self.scales = torch.tensor([0.002, 0.05], dtype=torch.float64)

    def test_physical_covariance_and_field_loss(self):
        # Different, nonuniform mean profiles of b and uy in the two tensors
        # distinguish a centered target from a full-flux target.
        self.pred[:, :, 0] += torch.tensor([3.0, -2.0, 1.0])
        self.target[:, :, 2] += torch.tensor([1.5, -4.0, 2.0])
        before = self.pred.clone()
        for dtype, tolerance in [(torch.float64, 1e-12), (torch.float32, 3e-6)]:
            pred, target, mean, std, scales = [
                x.to(dtype) for x in (self.pred, self.target, self.mean, self.std, self.scales)
            ]
            physical_p = (pred * std + mean).double().numpy()
            physical_t = (target * std + mean).double().numpy()
            q_pred = covariance_by_pairs(physical_p)
            q_target = covariance_by_pairs(physical_t)
            expected_flux = np.mean(((q_pred - q_target) / scales.double().numpy()[:, None])**2)
            expected_field = torch.mean((pred - target)**2).item()
            total, field, flux = experiment.training_losses(pred, target, mean, std, scales, 0.01)
            with self.subTest(dtype=dtype):
                np.testing.assert_allclose(experiment.fluctuating_flux(pred, mean, std).numpy(), q_pred,
                                           rtol=tolerance, atol=tolerance)
                np.testing.assert_allclose([total.item(), field.item(), flux.item()],
                                           [expected_field + 0.01*expected_flux, expected_field, expected_flux],
                                           rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(before, self.pred, atol=0, rtol=0)

    def test_horizontal_zero_mode_gradient_and_raw_diagnostic(self):
        pred = self.pred.requires_grad_()
        total, field, flux = experiment.training_losses(pred, self.target, self.mean, self.std, self.scales, 0.01)
        flux_gradient = torch.autograd.grad(flux, pred, retain_graph=True)[0]
        self.assertGreater(float(flux_gradient[:, :, 2].abs().max()), 1e-4)
        for i in (0, 2):
            self.assertLess(float(flux_gradient[:, :, i].sum(dim=-2).abs().max()), 1e-10)
        self.assertTrue(torch.equal(flux_gradient[:, :, 1], torch.zeros_like(flux_gradient[:, :, 1])))
        self.assertTrue(torch.equal(flux_gradient[:, :, 3], torch.zeros_like(flux_gradient[:, :, 3])))
        grad_total = torch.autograd.grad(total, pred, retain_graph=True)[0]
        grad_field = torch.autograd.grad(field, pred)[0]
        torch.testing.assert_close(grad_total, grad_field + 0.01 * flux_gradient, rtol=1e-12, atol=1e-12)
        original = parent.suite.losses(pred, self.target, self.mean, self.std, self.scales, 0.0)
        validation = experiment.training_losses(pred, self.target, self.mean, self.std, self.scales, 0.0)
        for new, old in zip(validation, original, strict=True):
            torch.testing.assert_close(new, old, rtol=0, atol=0)
        self.assertGreater(abs(float(original[2].detach()) - float(flux.detach())), 1e-4)

    def test_forward_raw_feedback(self):
        # A prediction with nonzero injected means must be available to the next step.
        # This uses the same rollout function and projection flag as the matched B arm.
        class Accumulate(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bump = torch.nn.Parameter(torch.tensor(0.35, dtype=torch.float64))

            def forward(self, history, condition):
                new = history[:, -1].clone()
                new[:, 2] = new[:, 2] + self.bump
                return new

        toy = Accumulate()
        context = torch.zeros_like(self.pred)
        pred = parent.suite.autoregressive(toy, context, torch.tensor([6., 10.]), 4)
        steps = torch.arange(1, 5, dtype=pred.dtype)
        torch.testing.assert_close(pred[:, :, 2].mean((-2, -1)), (steps * 0.35).expand(2, -1))
        total, _, _ = experiment.training_losses(pred, self.target, self.mean, self.std, self.scales, 0.01)
        grad = torch.autograd.grad(total, toy.bump)[0]
        self.assertGreater(abs(float(grad)), 1e-4)
        torch.testing.assert_close(pred[:, :, 2].mean((-2, -1)), (steps * 0.35).expand(2, -1))


if __name__ == "__main__":
    unittest.main()
