"""Post-hoc, read-only transport audit; never projects or replaces primary metrics.

Pilot:
  .venv/bin/python source/analysis/transport_physics_diagnostics.py \
    --input generated/fno_field/predictions.npz --pilot-data data/pilot.npz \
    --output generated/expert_review_20261115/physics_sidecar_field.json
Expanded study (manifest is required because NPZ omits noise-group metadata):
  python source/analysis/transport_physics_diagnostics.py \
    --input RUN/test_selected_fields.npz --manifest data_full/manifest.json \
    --output RUN/posthoc_transport_physics.json

Arrays must contain physical fields [case,horizon,channel,x,y], channel order
[b,ux,uy,p]. Both existing experiment schemas store unnormalized fields.
No checkpoint is loaded, no model is run, and no source array is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
from typing import Any

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def provenance(path: Path) -> dict[str, Any]:
    return {'path': str(path.resolve()), 'sha256': sha256(path), 'bytes': path.stat().st_size}


def components(field: np.ndarray) -> dict[str, float]:
    """Independent direct reductions for one finite [4,x,y] field."""
    values = np.asarray(field, dtype=np.float64)
    b, w = values[0], values[2]
    bm, wm = b.mean(axis=0), w.mean(axis=0)
    with np.errstate(over='ignore', invalid='ignore'):
        q = np.mean(b * w)
        mean_flow = np.mean(bm * wm)
        fluctuation = np.mean((b - bm[None, :]) * (w - wm[None, :]))
        velocity_rms = np.sqrt(np.mean(wm ** 2))
        residual = float(abs(q - mean_flow - fluctuation))
    return {'q': float(q), 'mean_flow_q': float(mean_flow),
            'fluctuation_q': float(fluctuation),
            'horizontal_mean_uy_rms': float(velocity_rms),
            'identity_residual': residual}


def compare_case(pred: np.ndarray, ref: np.ndarray, atol: float, rtol: float) -> dict[str, Any]:
    nonfinite_pred = int((~np.isfinite(pred)).sum())
    nonfinite_ref = int((~np.isfinite(ref)).sum())
    result: dict[str, Any] = {'nonfinite_prediction_values': nonfinite_pred,
                              'nonfinite_reference_values': nonfinite_ref}
    if nonfinite_pred or nonfinite_ref:
        return {**result, 'status': 'nonfinite_input', 'prediction': None, 'reference': None}
    p, r = components(pred), components(ref)
    if not all(np.isfinite(value) for value in [*p.values(), *r.values()]):
        return {**result, 'status': 'nonfinite_reduction', 'prediction': None, 'reference': None}
    identity_ok = all(c['identity_residual'] <= atol + rtol * max(abs(c['q']), abs(c['mean_flow_q']), abs(c['fluctuation_q'])) for c in [p, r])
    return {**result, 'status': 'finite' if identity_ok else 'identity_tolerance_failed',
            'prediction': p, 'reference': r}


def aggregate(cases: list[dict[str, Any]], flux_floor: float, velocity_floor: float) -> dict[str, Any]:
    statuses = [entry['status'] for entry in cases]
    invalid = sum(status != 'finite' for status in statuses)
    base = {'case_count': len(cases), 'invalid_case_count': invalid,
            'no_failed_cases_discarded': True,
            'nonfinite_prediction_values': sum(c['nonfinite_prediction_values'] for c in cases),
            'nonfinite_reference_values': sum(c['nonfinite_reference_values'] for c in cases)}
    if invalid:
        # Do not publish a finite aggregate over the surviving subset.
        return {**base, 'status': 'invalid_cases_present', 'metrics': None}
    if not cases:
        return {**base, 'status': 'empty', 'metrics': None}
    p = {key: np.asarray([c['prediction'][key] for c in cases]) for key in cases[0]['prediction']}
    r = {key: np.asarray([c['reference'][key] for c in cases]) for key in cases[0]['reference']}
    mean_abs = lambda values: float(np.mean(np.abs(values)))
    qref = mean_abs(r['mean_flow_q'])
    vref = float(r['horizontal_mean_uy_rms'].mean())
    metrics = {
        'q_mae': mean_abs(p['q'] - r['q']),
        'q_bias': float(np.mean(p['q'] - r['q'])),
        'q_reference_absmean': mean_abs(r['q']),
        'q_prediction_absmean': mean_abs(p['q']),
        'q_mean_flow_pred_absmean': mean_abs(p['mean_flow_q']),
        'q_mean_flow_reference_absmean': qref,
        'q_mean_flow_error_absmean': mean_abs(p['mean_flow_q'] - r['mean_flow_q']),
        'q_fluctuation_error_absmean': mean_abs(p['fluctuation_q'] - r['fluctuation_q']),
        'vertical_mean_rms_pred': float(p['horizontal_mean_uy_rms'].mean()),
        'vertical_mean_rms_reference': vref,
        'identity_residual_max': float(max(p['identity_residual'].max(), r['identity_residual'].max())),
        'mean_flow_reference_floor': flux_floor,
        'vertical_velocity_reference_floor': velocity_floor,
        'mean_flow_reference_below_floor': qref < flux_floor,
        'vertical_velocity_reference_below_floor': vref < velocity_floor,
        'mean_flow_ratio_to_floored_reference': mean_abs(p['mean_flow_q']) / max(qref, flux_floor),
        'vertical_velocity_ratio_to_floored_reference': float(p['horizontal_mean_uy_rms'].mean()) / max(vref, velocity_floor),
    }
    if not all(np.isfinite(v) for v in metrics.values()):
        return {**base, 'status': 'nonfinite_aggregation', 'metrics': None}
    return {**base, 'status': 'finite', 'metrics': metrics}


def case_metadata(data: Any, args: argparse.Namespace, ncases: int, nh: int) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    if 'trajectory_ids' in data:
        if args.manifest is None:
            raise ValueError('Expanded NPZ requires --manifest for explicit trajectory-to-group mapping.')
        manifest = json.loads(args.manifest.read_text())
        records = manifest['trajectories']
        mapping = {str(row['id']): row for row in records}
        if len(mapping) != len(records):
            raise ValueError('Duplicate trajectory IDs in manifest.')
        ids = [str(value) for value in data['trajectory_ids']]
        if len(ids) != ncases or len(set(ids)) != ncases:
            raise ValueError('Expanded case IDs must be unique and match the case count.')
        horizons = [int(value) for value in data['horizons']]
        origin = int(data['origin'])
        metadata = []
        for identifier in ids:
            row = mapping[identifier]
            metadata.append({'trajectory_id': identifier, 'noise_group': int(row['group_id']),
                             'origin': origin, 'rayleigh': float(row['rayleigh']),
                             'amplitude': float(row['amplitude'])})
        context = {'schema': 'expanded_selected_fields', 'manifest': provenance(args.manifest)}
    else:
        if args.pilot_data is None:
            raise ValueError('Pilot NPZ requires --pilot-data to map trajectory indices to verified group IDs.')
        with np.load(args.pilot_data, allow_pickle=False) as pilot:
            groups = np.asarray(pilot['group_ids'])
        indices = [int(value) for value in data['test_indices']]
        origins = [int(value) for value in data['origins']]
        if len(indices) * len(origins) != ncases or len(set(indices)) != len(indices):
            raise ValueError('Pilot test indices/origins do not match the preserved case ordering.')
        if any(index < 0 or index >= len(groups) for index in indices):
            raise ValueError('Pilot trajectory index outside group-map bounds.')
        metadata = [{'trajectory_id': f'pilot_index_{index}', 'noise_group': int(groups[index]),
                     'origin': origin, 'rayleigh': None, 'amplitude': None}
                    for index in indices for origin in origins]
        horizons = list(range(1, nh + 1))
        context = {'schema': 'pilot_predictions', 'pilot_group_map': provenance(args.pilot_data),
                   'case_order': 'test_indices outer loop, origins inner loop; matches source/train_fno.py'}
    if len(horizons) != nh or horizons != sorted(set(horizons)) or any(h < 1 for h in horizons):
        raise ValueError('Horizon coordinates must be unique positive increasing integers matching the array.')
    return horizons, metadata, context


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    if any(not np.isfinite(v) or v <= 0 for v in [args.flux_reference_floor, args.velocity_reference_floor]):
        raise ValueError('Reference floors must be finite and positive.')
    if any(not np.isfinite(v) or v < 0 for v in [args.identity_atol, args.identity_rtol]):
        raise ValueError('Identity tolerances must be finite and nonnegative.')
    with np.load(args.input, allow_pickle=False) as data:
        prediction, reference = data['prediction'], data['reference']
        if prediction.ndim != 5 or prediction.shape != reference.shape or prediction.shape[2] != 4:
            raise ValueError('Expected matching physical-field arrays [case,horizon,4,x,y].')
        if any(size < 1 for size in prediction.shape):
            raise ValueError('Empty dimensions are not supported.')
        horizons, metadata, context = case_metadata(data, args, prediction.shape[0], prediction.shape[1])
        arrays = {'prediction': prediction}
        if 'persistence' in data:
            arrays['persistence'] = data['persistence']
            if arrays['persistence'].shape != prediction.shape:
                raise ValueError('Persistence shape differs from prediction/reference.')
        result = {
            'evidence': 'computed exploratory post-hoc physical diagnostics; not a new primary metric or confirmatory experiment',
            'source_npz': provenance(args.input), 'source_schema': context,
            'input_dimensions': list(prediction.shape), 'input_dtype': str(prediction.dtype),
            'channel_order': ['b', 'ux', 'uy', 'p'], 'horizons': horizons,
            'configuration': None, 'config_provenance': None,
            'numerics': {'reduction_dtype': 'float64', 'rng_seed': None, 'solver_status': 'deterministic NumPy reductions; no solver',
                         'identity_atol': args.identity_atol, 'identity_rtol': args.identity_rtol,
                         'flux_reference_floor': args.flux_reference_floor, 'velocity_reference_floor': args.velocity_reference_floor},
            'definitions': {
                'q': 'mean_xy(b * uy)',
                'q_mean_flow': 'mean_y(mean_x(b) * mean_x(uy))',
                'q_fluctuation': 'mean_xy((b - mean_x(b)) * (uy - mean_x(uy)))',
                'vertical_mean_rms': 'sqrt(mean_y(mean_x(uy)^2)) per case, then arithmetic mean across cases',
                'identity_residual': 'abs(q - q_mean_flow - q_fluctuation), computed by independent reductions',
                'aggregation': 'Equal weight per forecast case; repeated origins and amplitudes in one noise group are not independent.',
                'reference_floor': 'Diagnostic ratio denominator only. No input, component, or primary metric is clipped or projected.',
                'nonfinite_policy': 'Every case retained and labeled. Any invalid case makes its aggregate metrics null; no surviving-case aggregate.',
                'interpretation': 'In incompressible horizontally periodic no-throughflow reference flow, mean_x(uy) vanishes at every y. Discrete reference values quantify residual; no pressure/wall/divergence projection applied.'},
            'by_variant': {}}
        config = args.config
        if config is None and (args.input.parent / 'frozen_config.json').exists():
            config = args.input.parent / 'frozen_config.json'
        if config is not None:
            result['configuration'] = json.loads(config.read_text())
            result['config_provenance'] = provenance(config)
        for variant, values in arrays.items():
            by_horizon = {}
            for hi, horizon in enumerate(horizons):
                cases = [{**metadata[i], **compare_case(values[i, hi], reference[i, hi], args.identity_atol, args.identity_rtol)} for i in range(len(metadata))]
                summarize = lambda entries: aggregate(entries, args.flux_reference_floor, args.velocity_reference_floor)
                groups = sorted({entry['noise_group'] for entry in cases})
                rayleighs = sorted({entry['rayleigh'] for entry in cases if entry['rayleigh'] is not None})
                by_horizon[str(horizon)] = {'all_cases': summarize(cases),
                    'by_noise_group': {str(group): summarize([entry for entry in cases if entry['noise_group'] == group]) for group in groups},
                    'by_rayleigh': {str(int(ra)): {'all_cases': summarize([entry for entry in cases if entry['rayleigh'] == ra]),
                        'by_noise_group': {str(group): summarize([entry for entry in cases if entry['rayleigh'] == ra and entry['noise_group'] == group]) for group in groups}}
                        for ra in rayleighs}, 'cases': cases}
            result['by_variant'][variant] = by_horizon
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot-data', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--flux-reference-floor', type=float, default=1e-8)
    parser.add_argument('--velocity-reference-floor', type=float, default=1e-8)
    parser.add_argument('--identity-atol', type=float, default=1e-12)
    parser.add_argument('--identity-rtol', type=float, default=1e-10)
    args = parser.parse_args()
    inferred_config = args.input.parent / 'frozen_config.json'
    protected = [args.input, args.pilot_data, args.manifest, args.config, Path(__file__)]
    if inferred_config.exists():
        protected.append(inferred_config)
    if args.output.resolve() in {path.resolve() for path in protected if path is not None}:
        parser.error('Output must not overwrite an input artifact.')
    result = analyze(args)
    result['command'] = shlex.join([sys.executable, *sys.argv])
    result['analysis_source'] = provenance(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(args.output.resolve()), 'source_sha256': result['source_npz']['sha256'],
                      'shape': result['input_dimensions'], 'horizons': result['horizons']}))


if __name__ == '__main__':
    main()
