"""Re-evaluate the published The Well Rayleigh–Bénard FNO on its original test set.

Release reference: https://github.com/PolymathicAI/the_well/tree/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a
Historical operator: https://github.com/neuraloperator/neuraloperator/tree/0.3.0
See LICENSE-The-Well.txt for the BSD license on the reference evaluation logic.
"""
import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

import h5py
import numpy as np
import torch
from torch import nn
import yaml


RELEASE = '560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a'
WEIGHTS = '5b50d7093e813b682535b59bc5c4c7a79fd4fe6533720e4dd17f437dc5598075'
FIELDS = ['buoyancy', 'pressure', 'velocity_x', 'velocity_y']
MODES = ['historical_raw', 'consistent_zscore', 'raw_persistence']
SHAPE = (5, 200, 512, 128)
BATCH = 64
CONTEXT = 4
WINDOWS = SHAPE[1] - CONTEXT
SOURCE = Path(__file__).with_name('source_manifest.json')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def load_model(checkpoint, device):
    """Load the published FP32 weights on the output-affecting old forward path."""
    checkpoint = Path(checkpoint)
    if sha(checkpoint) != WEIGHTS:
        raise ValueError('Checkpoint SHA-256 does not match the published model')
    # In v1.0.0 the fourier-block loop discards its returns; there is no
    # in-place change to x, domain padding, or dropout. Both retained MLPs
    # use one GELU internally and are composed without a GELU between them.
    sizes = [('lifting.fcs.0', 16, 256), ('lifting.fcs.1', 256, 128),
             ('projection.fcs.0', 128, 256), ('projection.fcs.1', 256, 4)]
    net = []
    with checkpoint.open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
        for i, (name, nc_in, nc_out) in enumerate(sizes):
            layer = nn.Conv2d(nc_in, nc_out, 1)
            for part, shape in [('weight', (nc_out, nc_in, 1, 1)), ('bias', (nc_out,))]:
                spec = header['model.' + name + '.' + part]
                start, end = spec['data_offsets']
                if spec['dtype'] != 'F32' or tuple(spec['shape']) != shape or end - start != 4 * np.prod(shape):
                    raise ValueError(f'Unexpected safetensors layer {name}.{part}')
                f.seek(8 + n + start)
                weight = np.frombuffer(f.read(end - start), dtype='<f4').copy().reshape(shape)
                with torch.no_grad():
                    getattr(layer, part).copy_(torch.from_numpy(weight))
            net.append(layer)
            if i in (0, 2):
                net.append(nn.GELU(approximate='none'))
    return nn.Sequential(*net).eval().to(device)


def attr_names(group):
    return [item.decode() if isinstance(item, bytes) else str(item)
            for item in group.attrs['field_names']]


def validate_h5(f):
    """Use the stored per-order attribute lists, as in WellDataset."""
    if attr_names(f['t0_fields']) != FIELDS[:2] or attr_names(f['t1_fields']) != ['velocity'] or attr_names(f['t2_fields']):
        raise ValueError(f'Unexpected channel order in {f.filename}')
    for name in FIELDS[:2]:
        if f['t0_fields'][name].shape != SHAPE:
            raise ValueError(f'Unexpected scalar shape: {name}')
    if f['t1_fields']['velocity'].shape != (*SHAPE, 2) or int(f.attrs['n_trajectories']) != SHAPE[0]:
        raise ValueError(f'Unexpected velocity shape or trajectory count in {f.filename}')


def load_frames(f, tr, frame_count, device):
    # One sequential read of each field per trajectory amortizes HDF5 I/O
    # across the overlapping one-step windows; the model sees four frames.
    x = np.empty((frame_count, 4, *SHAPE[2:]), dtype=np.float32)
    for c, name in enumerate(FIELDS[:2]):
        x[:, c] = f['t0_fields'][name][tr, :frame_count]
    velocity = f['t1_fields']['velocity'][tr, :frame_count]
    x[:, 2:] = np.moveaxis(velocity, -1, 1)
    return torch.from_numpy(x).to(device)


def read_stats(path, device):
    stats = yaml.safe_load(path.read_text())
    def tensor(k):
        d = stats[k]
        return torch.tensor([d['buoyancy'], d['pressure'], *d['velocity']],
                            dtype=torch.float32, device=device).view(1, 4, 1, 1)
    mean, std = tensor('mean'), tensor('std')
    if not (torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
        raise ValueError('Invalid normalization statistics')
    return mean, std


def score(pred, ref):
    # The Well's historic VRMSE.eval: spatial sample std (torch default
    # correction=1), one value per sample/field; epsilon is inside the root.
    spatial = (-2, -1)
    mse = (pred - ref).square().mean(spatial)
    return (mse / (ref.std(spatial).square() + 1e-7)).sqrt()


def model_windows(frames, start, stop):
    piece = frames[start:stop + CONTEXT - 1].unfold(0, CONTEXT, 1)
    return piece.permute(0, 4, 1, 2, 3).reshape(stop - start, 16, *frames.shape[-2:]).contiguous()


@torch.inference_mode()
def evaluate_trajectory(net, frames, count, microbatch, mean, std):
    raw = torch.nan_to_num(frames)
    normalized = torch.nan_to_num((frames - mean) / std)
    scores = []
    for start in range(0, count, microbatch):
        end = min(count, start + microbatch)
        batch_scores = []
        for series in (raw, normalized):
            pred = net(model_windows(series, start, end))
            targets = series[start + CONTEXT:end + CONTEXT]
            batch_scores.append(score(pred, targets))
        batch_scores.append(score(raw[start+CONTEXT-1:end+CONTEXT-1], raw[start+CONTEXT:end+CONTEXT]))
        scores.append(torch.stack(batch_scores, dim=1).cpu().numpy())
    a = np.concatenate(scores)
    if a.shape != (count, len(MODES), len(FIELDS)) or not np.isfinite(a).all():
        raise ValueError('Missing or nonfinite window-level metric values')
    return a


def get_inputs(args):
    data = args.data_root or args.root / 'rayleigh_benard'
    test = data / 'data/test' if (data / 'data/test').is_dir() else data
    stats = args.stats or args.root / 'rayleigh_benard/stats.yaml'
    ckpt = args.checkpoint or args.root / 'model/model.safetensors'
    manifest = read_json(SOURCE)
    h5 = sorted((f for f in manifest['files'] if f['path'].endswith('.hdf5')), key=lambda x: x['path'])
    if len(h5) != 35:
        raise ValueError('Pinned source manifest must contain all 35 official test files')
    if args.max_windows is None:
        expected = {Path(r['path']).name for r in h5}
        actual = {p.name for p in test.glob('*.hdf5')}
        if actual != expected:
            raise ValueError(f'Official test set differs: missing={expected-actual}, extra={actual-expected}')
    for path, key in [(stats, 'stats.yaml'), (ckpt, 'model.safetensors')]:
        row = next(r for r in manifest['files'] if Path(r['path']).name == key)
        if path.stat().st_size != row['size'] or sha(path) != row['sha256']:
            raise ValueError(f'Invalid official source: {path}')
    return test, stats, ckpt, h5


def reduce_scores(array, full):
    # Replay the original 64-member batch partition regardless of forward
    # microbatch. Official validation_loop adds loss / n_batches in FP32.
    out = OrderedDict()
    for mi, mode in enumerate(MODES):
        vals = torch.from_numpy(array[:, mi].copy())
        batches = vals.split(BATCH)
        if full and any(len(b) != BATCH for b in batches):
            raise ValueError('Partial official batch in full report')
        per_field, total = torch.zeros(4), torch.tensor(0.)
        for b in batches:
            fields = b.mean(0)
            per_field += fields / len(batches)
            total += fields.mean() / len(batches)
        out[mode] = {
            'mean_vrmse': total.item() if full else vals.mean().item(),
            'per_field': dict(zip(FIELDS, (per_field if full else vals.mean(0)).tolist())),
            'all_windows_float64_crosscheck': float(array[:, mi].mean(dtype=np.float64)),
        }
    return out


def run(args, output):
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    test, stats, ckpt, entries = get_inputs(args)
    net = load_model(ckpt, device)
    mean, std = read_stats(stats, device)
    total = len(entries) * SHAPE[0] * WINDOWS
    full_count = total // BATCH * BATCH
    full = args.max_windows is None
    limit = full_count if full else min(full_count, args.max_windows)
    gpu = torch.cuda.get_device_name(device) if device.type == 'cuda' else None
    opts = {'protocol': 'historical_raw_primary_v1', 'official_release': RELEASE, 'checkpoint_sha256': WEIGHTS,
            'manifest_sha256': sha(SOURCE), 'evaluator_sha256': sha(Path(__file__)),
            'stats_sha256': sha(stats), 'scope': 'full_official_test' if full else 'smoke_subset',
            'planned_scored_windows': limit, 'microbatch': args.microbatch, 'official_batch_size': BATCH,
            'drop_last_globally': True, 'field_order': FIELDS, 'context_frames': CONTEXT,
            'torch_version': str(torch.__version__), 'torch_cuda': torch.version.cuda,
            'device': str(device), 'gpu': gpu, 'precision': 'float32, no autocast; historical high matmul precision / cuDNN TF32 permitted on CUDA',
            'torch_cudnn': torch.backends.cudnn.version()}
    state_dir = output / ('full_trajectory_scores' if full else f'smoke_trajectory_scores_{limit}')
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = state_dir / 'evaluation_config.json'
    if cfg_path.exists() and read_json(cfg_path) != opts:
        raise ValueError(f'Incompatible partial evaluation at {state_dir}')
    atomic_json(cfg_path, opts)
    rows, all_scores = [], []
    seen = 0
    start = time.monotonic()
    for fi, row in enumerate(entries):
        if seen >= limit:
            break
        path = test / Path(row['path']).name
        if path.stat().st_size != row['size'] or sha(path) != row['sha256']:
            raise ValueError(f'Official test file digest mismatch: {path}')
        with h5py.File(path, 'r') as f:
            validate_h5(f)
            for tr in range(SHAPE[0]):
                if seen >= limit:
                    break
                count = min(WINDOWS, limit-seen)
                arrpath = state_dir / f'file{fi:02d}_trajectory{tr}.npy'
                if arrpath.exists():
                    scores = np.load(arrpath, allow_pickle=False)
                    if scores.dtype != np.float32 or scores.shape != (count, 3, 4) or not np.isfinite(scores).all():
                        raise ValueError(f'Invalid resume score file {arrpath}')
                else:
                    frames = load_frames(f, tr, CONTEXT + count, device)
                    scores = evaluate_trajectory(net, frames, count, args.microbatch, mean, std)
                    del frames
                    tmp = arrpath.with_suffix('.tmp')
                    with tmp.open('wb') as outfile:
                        np.save(outfile, scores, allow_pickle=False)
                    os.replace(tmp, arrpath)
                rows.append({'file':path.name,'file_sha256':row['sha256'],'trajectory_index':tr,'windows':count,
                             'first_global_window':seen, 'score_file':str(arrpath.relative_to(output)),
                             'score_file_sha256':sha(arrpath),
                             'mean_vrmse':dict(zip(MODES,scores.mean(axis=(0,2),dtype=np.float64).tolist()))})
                all_scores.append(scores)
                seen += count
        print(f'{fi+1}/{len(entries)} test files, {seen}/{limit} windows, {time.monotonic()-start:.1f}s', flush=True)
    if seen != limit:
        raise ValueError(f'Incomplete coverage: {seen} of {limit} windows')
    metrics = reduce_scores(np.concatenate(all_scores), full)
    primary = metrics['historical_raw']['mean_vrmse']
    summary = dict(opts, status='complete' if full else 'smoke_complete', result_type='computed independent checkpoint inference',
                   completed_at_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                   full_dataset_candidate_windows=total, full_dataset_dropped_windows=total-full_count,
                   evaluated_files=len({r['file'] for r in rows}), evaluated_trajectories=len(rows),
                   evaluated_windows=seen, horizons=[1], seeds='official released weights; original training seed unavailable',
                   metric='Per-window, per-component sqrt(spatial MSE / (spatial sample variance + 1e-7)); equally weighted components',
                   score_axes=['window',MODES,FIELDS], results=metrics, trajectories=rows,
                   published_single_step_test_vrmse=0.8395,
                   historical_minus_published=primary-0.8395 if full else None,
                   agrees_at_reported_precision=(round(primary,4) == 0.8395) if full else None,
                   timing_seconds_this_invocation=time.monotonic()-start)
    target = output / ('final_summary.json' if full else f'smoke_summary_{limit}.json')
    atomic_json(target, summary)
    print(json.dumps({'summary':str(target),'scope':summary['scope'],'windows':seen,'metrics':metrics}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,help='root created by official_well_baseline/stage.py')
    parser.add_argument('--data-root',type=Path,help='dataset directory or data/test')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--stats',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--microbatch',type=int,default=4)
    parser.add_argument('--max-windows',type=int,help='first N ordered windows for smoke only')
    args=parser.parse_args()
    if args.root is None and not all((args.data_root,args.checkpoint,args.stats)):
        parser.error('Supply --root or all of --data-root, --checkpoint and --stats')
    if args.microbatch <= 0 or (args.max_windows is not None and args.max_windows <= 0):
        parser.error('Microbatch and any smoke window count must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output / '.evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args,args.output)


if __name__ == '__main__':
    main()
