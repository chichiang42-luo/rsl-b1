"""Independent, selection-gated evaluation of frozen explicit structure models.

Run with ``python -m scripts.rsl_v02_postfreeze --help``. No encoder training,
image generation, model selection, or test-dependent tuning is performed here.
"""
from scripts.eval_runtime import configure
configure()

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import pdist, squareform

from models.rsl_v02_latent import LatentEncoder
from models.rsl_v02_basis import Basis
from scripts.eval_io import SPLITS, images, indices, load_embeddings, read_json, write_json
from scripts.evaluate_stage2 import FACTORS, variables
from scripts.export_rsl_v02_formula import evaluate_formula
from scripts.final_vit_similarity import unit_trace_probes
from scripts.stage2_metrics import CUTS, evaluate_arrays
from scripts.stage2_scan import STEPS, analyze_scan


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def require_selected(run, selection_seal):
    """Must precede metadata reads, including failed or unselected runs."""
    run, selection_seal = Path(run), Path(selection_seal)
    if not selection_seal.is_file():
        raise ValueError('A completed selection_seal is required before independent evaluation')
    seal = read_json(selection_seal)
    if seal.get('test_used') is not False:
        raise ValueError('Selection seal must explicitly exclude test selection')
    flags = [seal[k] for k in ('metadata_used', 'generator_coordinates_used') if k in seal]
    if not flags or any(flag is not False for flag in flags):
        raise ValueError('Selection seal must explicitly exclude true-variable selection')

    def values(obj):
        if isinstance(obj, dict):
            for item in obj.values():
                yield from values(item)
        elif isinstance(obj, list):
            for item in obj:
                yield from values(item)
        elif isinstance(obj, str):
            yield obj

    selected = set(values(seal.get('selected', {})))
    seal_root = next((p for p in selection_seal.resolve().parents if p.name == 'stage_a'),
                     selection_seal.resolve().parent)
    matched_id = None
    for candidate in selected:
        relative = Path(candidate.replace('\\', '/'))
        if relative.is_absolute() or '..' in relative.parts:
            continue
        if len(relative.parts) > 1:
            if (seal_root/relative).resolve() == run.resolve():
                matched_id = candidate
                break
        elif candidate == run.name:
            # Historical pilot/synthetic IDs were basenames. Accept only when
            # that name identifies exactly one directory in this seal's scope.
            matches = {p.resolve() for p in seal_root.rglob(candidate) if p.is_dir()}
            if matches == {run.resolve()}:
                matched_id = candidate
                break
    if matched_id is None:
        raise ValueError(f'Run is not selected by seal: {run.name}')
    return dict(path=str(selection_seal.resolve()), sha256=sha256(selection_seal), run_id=matched_id)


def align_rows(array, source_names, target_names):
    """Align by exact filenames, rejecting missing, extra, or duplicate rows."""
    if len(array) != len(source_names) or len(set(source_names)) != len(source_names):
        raise ValueError('Invalid or duplicate source filename mapping')
    if len(set(target_names)) != len(target_names) or set(source_names) != set(target_names):
        raise ValueError('Source and target filenames differ')
    lookup = {name: i for i, name in enumerate(source_names)}
    return np.asarray(array)[[lookup[name] for name in target_names]]


def frozen_transform(run):
    """Load only exported h/g and their saved train normalization; no refitting."""
    run = Path(run)
    formula, norm = read_json(run/'formula.json'), read_json(run/'normalization.json')
    latent = formula['latent']
    h = LatentEncoder(latent['input_dim'], latent['k'], latent['kind'])
    h.load_state_dict(torch.load(run/latent['weights'], map_location='cpu', weights_only=True))
    h.eval().requires_grad_(False)
    basis = Basis(latent['k'], formula['config']['family'], terms=formula['terms']).eval()
    coefficients = torch.from_numpy(np.load(run/formula['coefficient_file'], allow_pickle=False)).float()
    basis_scales = torch.tensor(formula['basis_scales'], dtype=torch.float32)
    mean, scale = np.asarray(norm['mean'], dtype=np.float64), float(norm['scale'])
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(mean).all():
        raise ValueError('Invalid saved training normalization')

    def transform(raw):
        raw = np.asarray(raw)
        if raw.ndim != 2 or raw.shape[1] != len(mean) or not np.isfinite(raw).all():
            raise ValueError('Invalid frozen representation')
        normalized = ((raw.astype(np.float64)-mean)/scale).astype(np.float32)
        with torch.inference_mode():
            u = np.concatenate([h(torch.from_numpy(x)).numpy() for x in np.array_split(
                normalized, max(1, (len(normalized)+1023)//1024))])
        # Primary model evaluation matches training's actual FP32 operations.
        with torch.inference_mode():
            normalized_hat = ((basis(torch.from_numpy(u))/basis_scales) @ coefficients).numpy()
        independent = evaluate_formula(run, u)
        error = float(np.max(np.abs(independent-normalized_hat)))
        transform.formula_checks.append(dict(n_samples=len(raw), max_abs_normalized_error=error,
                                            tolerance=1e-5, within_tolerance=bool(error <= 1e-5),
                                            primary='torch_float32', independent='numpy_float64'))
        z_hat = normalized_hat.astype(np.float64)*scale+mean
        if not np.isfinite(u).all() or not np.isfinite(z_hat).all():
            raise ValueError('Nonfinite exported model output')
        return dict(z=raw, u=u, z_hat=z_hat)

    transform.formula_checks = []
    return transform


def evaluate_representation(z, y, names, sample, pixel_distances, interior=None):
    """Original stage2 metrics plus final-report shared scalar probe protocol."""
    if len(z['test']) < 51:
        raise ValueError('Old multiscale dimension protocol requires at least 51 test rows')
    metrics, arrays = evaluate_arrays(z, y, names, sample, pixel_distances, interior)
    scores = {s: (np.asarray(a, dtype=np.float64)-arrays['pca_center']) @ arrays['pca_axes']
              for s, a in z.items()}
    shared = {}
    for d in sorted(set(min(k, scores['train'].shape[1]) for k in CUTS)):
        result, fitted = unit_trace_probes(scores, d, y, names, interior)
        shared[str(d)] = result
        arrays.update({f'shared_{d}_{key}': value for key, value in fitted.items()})
    metrics['shared_scale_probes'] = shared
    metrics['shared_scale_probe_protocol'] = (
        'final_vit_similarity.unit_trace_probes: all train PCs determine one scalar before '
        'truncation; OLS rcond=1e-8; fixed tanh128 seed34194; ridge=1e-6 per train row. '
        'Legacy per-PC standardized probes remain separately under truncation.')
    metrics['degenerate_train_covariance'] = bool(np.var(z['train'], axis=0, ddof=1).sum() < 1e-12)
    return metrics, arrays


def reuse_scan(transform, embeddings, trajectory, design_path, source_cache, output):
    """Consume caller-identified existing scan cache, never regenerate scan images."""
    if Path(source_cache).resolve() != Path(embeddings).resolve():
        raise ValueError('Scan source cache must identify the same frozen encoder embeddings')
    design = read_json(design_path)
    if tuple(design['derivative_steps_px']) != STEPS:
        raise ValueError('Scan steps differ from the original fixed Jacobian protocol')
    with np.load(trajectory, allow_pickle=False) as old:
        if not np.array_equal(old['params'], np.asarray(design['params'])):
            raise ValueError('Scan filename/design parameter alignment mismatch')
        values = transform(old['z'])
    result = {}
    for name, z in values.items():
        directory = Path(output)/name
        analyze_scan(directory, z, design)
        result[name] = read_json(directory/'metrics.json')
    return dict(status='completed', source_embedding_cache=str(Path(source_cache).resolve()),
                provenance='Caller-declared original encoder cache; no encoder re-inference.',
                trajectory_sha256=sha256(trajectory), design_sha256=sha256(design_path),
                representations=result)


def evaluate_run(run, embeddings, dataset, selection_seal, output=None, pixel_cache=None,
                 scan_trajectory=None, scan_design=None, scan_embedding_cache=None):
    """Evaluate one selected explicit run. Writes only to a new result directory.

    ``dataset`` is the unchanged dataset directory. ``embeddings`` must be the
    exact source cache used for train/val fitting. Optional scan inputs must come
    from that same encoder; the recorded provenance is caller-declared.
    """
    run, embeddings, dataset = Path(run), Path(embeddings), Path(dataset)
    selection = require_selected(run, selection_seal)
    identity = read_json(run/'identity.json')
    config = identity['config']
    if config.get('dataset') != dataset.name or dataset.name not in FACTORS:
        raise ValueError('Dataset differs from selected run identity')
    if 'cache' in config and Path(config['cache']).resolve() != embeddings.resolve():
        raise ValueError('Embedding cache differs from selected run identity')
    raw, files = load_embeddings(embeddings)
    for split in ('train', 'val'):
        if array_hash(raw[split]) != identity[f'{split}_hash']:
            raise ValueError(f'{split} embeddings differ from selected training run')
    if len(raw['test']) < 384:
        raise ValueError('Frozen final-report protocol requires the fixed 384 test sample pool')
    output = Path(output) if output else run/'postfreeze'
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing results: {output}')
    if any(p is not None for p in (scan_trajectory, scan_design, scan_embedding_cache)) and not all(
            p is not None for p in (scan_trajectory, scan_design, scan_embedding_cache)):
        raise ValueError('Scan requires trajectory, design, and original embedding-cache identity')
    transform = frozen_transform(run)
    representations = {name: {} for name in ('z', 'u', 'z_hat')}
    for split in SPLITS:
        for name, array in transform(raw[split]).items():
            representations[name][split] = array

    # This is intentionally the first metadata read in the entire evaluation.
    y = variables(dataset, files, FACTORS[dataset.name])
    if pixel_cache:
        pixels, pixel_files = load_embeddings(Path(pixel_cache))
        x = align_rows(pixels['test'], pixel_files['test'], files['test'])
    else:
        pixels, pixel_files = images(dataset, 'test')
        x = align_rows(pixels, pixel_files, files['test'])
    sample = indices(len(x), 384)
    px = {key: squareform(pdist(x[sample], metric))
          for key, metric in (('L1', 'cityblock'), ('L2', 'euclidean'))}
    interior = ((y['test'][:, 0] >= 13) & (y['test'][:, 0] <= 17)
                if dataset.name == 'circles_radius_holdout' else None)
    if interior is not None and not interior.any():
        raise ValueError('Holdout dataset has no deep-interval [13,17] test rows')
    output.mkdir(parents=True, exist_ok=True)
    result = dict(schema_version=1, run=str(run.resolve()), selection=selection,
                  embedding_cache=str(embeddings.resolve()), dataset=str(dataset.resolve()),
                  split_counts={s: len(raw[s]) for s in SPLITS},
                  relation_indices=sample.tolist(), relation_files=[files['test'][i] for i in sample],
                  relation_pairs=len(sample)*(len(sample)-1)//2,
                  test_files=files['test'], representations={},
                  protocol='Original stage2_metrics.evaluate_arrays and final_vit_similarity.unit_trace_probes; '
                           'full test structure/probes; identical fixed384 pixel L1/L2 versus feature L2; '
                           'train-only PCA and all probe fitting; no test hyperparameter selection.',
                  artifact_sha256={name: sha256(run/name) for name in (
                      'formula.json', 'coefficients.npy', 'latent_encoder.pt', 'normalization.json', 'identity.json')})
    for name, z in representations.items():
        metrics, arrays = evaluate_representation(z, y, FACTORS[dataset.name], sample, px, interior)
        result['representations'][name] = metrics
        np.savez_compressed(output/f'{name}_fits_and_predictions.npz', **arrays,
                            **{f'{s}_representation': z[s] for s in SPLITS})
    result['scan'] = (reuse_scan(transform, embeddings, scan_trajectory, scan_design,
                                scan_embedding_cache, output/'scans') if scan_trajectory else
                      dict(status='pending', reason='No matched existing encoder trajectory/design supplied; '
                           'independent-variable scans, Jacobian singular values, and far-input near-map '
                           'fractions have not been evaluated.'))
    result['matched_holdout'] = dict(status='pending', reason='This evaluator measures the original source '
        'splits only. Common-image full-versus-holdout inference, pixel-overlap removal, and paired '
        'holdout comparison require separately verified original holdout-trained encoder provenance; '
        'no full-range encoder is represented as a holdout-trained encoder.')
    result['formula_consistency_checks'] = transform.formula_checks
    result['formula_consistency_policy'] = 'Primary outputs are Torch FP32; NumPy float64 is an independent check. '
    result['formula_consistency_policy'] += 'Test discrepancies are reported without reselection or tuning.'
    write_json(output/'metrics.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'embeddings', 'dataset', 'selection-seal'):
        parser.add_argument('--'+arg, type=Path, required=True)
    for arg in ('output', 'pixel-cache', 'scan-trajectory', 'scan-design', 'scan-embedding-cache'):
        parser.add_argument('--'+arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = evaluate_run(**vars(args))
    print(f"Completed frozen independent evaluation: {result['run']}")


if __name__ == '__main__':
    main()
