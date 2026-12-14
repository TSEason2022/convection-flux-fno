"""Deterministic model/projection checks, including a real stored pilot context."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import autoregressive, build_conditioned_model, project_horizontal_mean_uy


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,
                        default=Path('generated/qa/factorial_model_checks.json'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    seed = 20261116
    torch.manual_seed(seed)
    mean = torch.tensor([0.4, -0.2, 0.37, 0.1], dtype=torch.float64)
    std = torch.tensor([0.3, 0.7, 1.7, 0.9], dtype=torch.float64)
    z = torch.randn(2, 4, 8, 6, dtype=torch.float64, requires_grad=True)
    p = project_horizontal_mean_uy(z, mean, std)
    physical = p*std[None, :, None, None]+mean[None, :, None, None]
    mass_error = float(physical[:, 2].mean(-2).abs().max().detach())
    assert mass_error < 1e-12
    assert torch.equal(p[:, [0, 1, 3]], z[:, [0, 1, 3]])
    idem_error = float((project_horizontal_mean_uy(p, mean, std)-p).abs().max().detach())
    assert idem_error < 1e-12
    gradcheck = torch.autograd.gradcheck(
        lambda v: project_horizontal_mean_uy(v, mean, std),
        (z,), eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert gradcheck
    # A uniform physical-uy shift is removed, while general perturbations remain trainable.
    shifted = z.detach().clone(); shifted[:, 2] += 1.25/std[2]
    torch.testing.assert_close(project_horizontal_mean_uy(shifted, mean, std),
                               p.detach(), rtol=1e-12, atol=1e-12)

    y = (torch.arange(16)+.5)/16
    config = dict(architecture='fno', width=4, modes_x=3, modes_y=3,
                  blocks=2, y_padding=4)
    models = []
    for enabled in [False, False, True, True]:
        torch.manual_seed(seed)
        models.append(build_conditioned_model(y, config, channel_mean=mean,
                                             channel_std=std, projection=enabled))
    hashes = [state_hash(m) for m in models]
    assert len(set(hashes)) == 1
    assert len(set(sum(p.numel() for p in m.parameters()) for m in models)) == 1
    assert all(not b.requires_grad for m in models for b in m.buffers())
    assert all('project_mean_uy' not in m.state_dict() for m in models)
    context = torch.randn(2, 4, 4, 32, 16)
    context_saved = context.clone()
    condition = torch.tensor([6., 10.])
    with torch.no_grad():
        raw = models[0](context, condition)
        projected = models[2](context, condition)
        assert torch.equal(raw, context[:, -1])
        torch.testing.assert_close(projected, project_horizontal_mean_uy(
            context[:, -1], models[2].normalization_mean, models[2].normalization_std),
            rtol=0, atol=0)
    assert torch.equal(context, context_saved)
    # Nonzero residual heads avoid vacuous zero-initialization gradient checks.
    with torch.no_grad():
        models[0].project[-1].weight.normal_(0, .1)
        models[0].project[-1].bias.normal_(0, .1)
    for m in models[1:]:
        m.load_state_dict(models[0].state_dict())
    with torch.no_grad():
        raw = models[0](context, condition)
        projected = models[2](context, condition)
        assert torch.equal(raw[:, [0, 1, 3]], projected[:, [0, 1, 3]])
        torch.testing.assert_close(projected, project_horizontal_mean_uy(
            raw, models[2].normalization_mean, models[2].normalization_std), rtol=0, atol=0)
        shift_error = float((models[2](context.roll(3, -2), condition)-projected.roll(3, -2)).abs().max())
        assert shift_error < 2e-5
    context.requires_grad_()
    predicted = autoregressive(models[2], context, condition, 4)
    physical = predicted*models[2].normalization_std[None, None, :, None, None]+models[2].normalization_mean[None, None, :, None, None]
    rollout_mass_error = float(physical[:, :, 2].mean(-2).abs().max().detach())
    assert rollout_mass_error < 2e-6
    weights = torch.randn_like(predicted[:, -1])
    (predicted[:, -1]*weights).mean().backward()
    assert torch.isfinite(context.grad).all()
    context_gradients = [float(context.grad[:, i].abs().sum()) for i in range(4)]
    assert all(v > 0 for v in context_gradients)
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in models[2].parameters())

    root = Path(__file__).resolve().parents[1]
    pilot_path = root/'data/pilot.npz'
    real = {'status': 'not_available'}
    if pilot_path.exists():
        with np.load(pilot_path, allow_pickle=False) as data:
            fields = data['fields'][0, 20:24].astype(np.float32)
            yy = data['y']
        with np.load(root/'generated/fno_field/predictions.npz', allow_pickle=False) as norms:
            mu, sd = norms['mean'], norms['std']
        normalized = torch.from_numpy(((fields-mu[None, :, None, None])/sd[None, :, None, None])[None])
        model = build_conditioned_model(yy, config, channel_mean=mu, channel_std=sd, projection=True)
        with torch.no_grad():
            pred = autoregressive(model, normalized, torch.tensor([6.]), 4)
            phys = pred*model.normalization_std[None, None, :, None, None]+model.normalization_mean[None, None, :, None, None]
            error = float(phys[:, :, 2].mean(-2).abs().max())
        assert error < 2e-6
        real = {'status': 'PASS', 'context_shape': list(normalized.shape),
                'physical_mean_uy_max_abs_error': error,
                'input_file': str(pilot_path), 'training_normalization_source': 'generated/fno_field/predictions.npz'}
    try:
        build_conditioned_model(y, config, projection=True)
        raise AssertionError('Projection accepted missing normalization')
    except ValueError:
        pass
    result = {
        'status': 'PASS', 'seed': seed, 'device': 'cpu', 'torch': torch.__version__,
        'command': '.venv/bin/python factorial_study/test_models.py',
        'source_sha256': hashlib.sha256((root/'factorial_study/models.py').read_bytes()).hexdigest(),
        'synthetic_dimensions': list(context.shape), 'autoregressive_steps': 4,
        'physical_projection_max_abs_mean_uy_float64': mass_error,
        'projection_idempotence_max_abs_error_float64': idem_error,
        'autograd_gradcheck': bool(gradcheck),
        'four_arm_initial_state_hashes': hashes,
        'unchanged_other_channels': True, 'initial_context_unchanged': True,
        'projection_added_trainable_parameters': 0,
        'nonzero_head_horizontal_shift_max_abs_error': shift_error,
        'four_step_physical_mean_uy_max_abs_error_float32': rollout_mass_error,
        'input_history_gradient_l1': context_gradients,
        'real_pilot': real,
        'tolerances': {'float64_mean_and_idempotence': 1e-12, 'float32_physical_mean': 2e-6, 'horizontal_shift': 2e-5,
                       'gradcheck_eps': 1e-6, 'gradcheck_atol': 1e-6, 'gradcheck_rtol': 1e-4},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
