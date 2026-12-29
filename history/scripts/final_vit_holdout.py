"""Matched frozen CNN/ViT and baseline evaluation on the radius holdout images.

Only writes under outputs/rsl_vit_v01/final/holdout. Reuses training-only fits
from stage2_metrics, and never fits or changes an image encoder.
"""
from scripts.eval_runtime import configure
configure()

import argparse
import csv
import hashlib
from pathlib import Path
import joblib
import numpy as np
import torch
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kendalltau, rankdata

from models.factory import build_encoder
from scripts.analyze_structure import correlation, relation_metrics, ranked_neighbors
from scripts.eval_io import images, indices, read_json, write_json
from scripts.evaluate_rsl import extract
from scripts.evaluate_stage2 import stage2_analytic
from scripts.evaluate_baselines import isomap_input
from scripts.stage2_matched_holdout import pixel_hashes
from scripts.stage2_metrics import errors, make_inputs
from scripts.stage2_scan import analyze_scan

OUT = Path('outputs/rsl_vit_v01/final/holdout')
DATASETS = ('circles_v1', 'circles_radius_holdout')
GROUPS = ('A', 'B', 'C', 'D001', 'D01', 'D1', 'E0', 'E01')
SEEDS = (42, 43, 44)
VERSION = 1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def masks_for(radius, overlap):
    """All masks index the original 1000-file order; relation rows intersect 384."""
    base = {'test': np.ones(len(radius), bool),
            'held_out_12_18': (radius >= 12) & (radius <= 18),
            'interior_13_17': (radius >= 13) & (radius <= 17)}
    return {**base, **{key + '_v1_train_disjoint': value & ~overlap
                      for key, value in base.items()}}


def apply_saved_fits(z, fit):
    """Exact inference of train-fitted stage2 probes/curves, with no refitting."""
    scores = (z.astype(np.float64) - fit['pca_center']) @ fit['pca_axes']
    predictions = {}
    dims = sorted(int(k.rsplit('_', 1)[1]) for k in fit.files if k.startswith('probe_center_'))
    for d in dims:
        features = (scores[:, :d] - fit[f'probe_center_{d}']) / fit[f'probe_std_{d}']
        w, b = make_inputs(d)
        for kind in ('linear', 'nonlinear'):
            design = features if kind == 'linear' else np.column_stack((features, np.tanh(features @ w + b)))
            predictions[f'{kind}_{d}'] = design @ fit[f'{kind}_weights_{d}'] + fit[f'{kind}_bias_{d}']
    u = scores[:, 0] / float(fit['curve_coordinate_scale'])
    residuals = {}
    for degree in (1, 2, 3, 5):
        pred = np.polynomial.polynomial.polyvander(u, degree) @ fit[f'curve_weights_{degree}'] + fit['curve_train_center']
        residuals[str(degree)] = np.mean((pred - z) ** 2, axis=1)
    sign = correlation(rankdata(fit['variables_train'][:, 0]), rankdata(fit['train_pc'][:, 0]))
    return scores, predictions, residuals, -1 if sign is not None and sign < 0 else 1


def evaluate_matched(z, radius, masks, sample, pixel_distances, fit):
    scores, predictions, residuals, sign = apply_saved_fits(z, fit)
    metrics = {}
    # Equal masks (test and [12,18]) share computation, but retain explicit names.
    cache = {}
    for name, mask in masks.items():
        cache_key = mask.tobytes()
        if cache_key in cache:
            metrics[name] = cache[cache_key]
            continue
        chosen = np.flatnonzero(mask[sample])
        rows = sample[chosen]
        dz = pdist(z[rows], 'euclidean')
        tri = np.triu_indices(len(rows), 1)
        rel = {key: relation_metrics(value[np.ix_(chosen, chosen)][tri], dz)
               for key, value in pixel_distances.items()}
        tau = kendalltau(scores[mask, 0], radius[mask], variant='b').statistic
        item = dict(count=int(mask.sum()), relation_count=len(rows), relation=rel,
                    order=dict(kendall_oriented=float(tau * sign) if np.isfinite(tau) else None,
                               spearman=correlation(rankdata(scores[mask, 0]), rankdata(radius[mask]))),
                    curves={}, probes={})
        variance = float(np.var(z[mask], dtype=np.float64, axis=0).mean())
        for degree, error in residuals.items():
            mse = float(error[mask].mean())
            item['curves'][degree] = dict(mse=mse, normalized_error=mse / variance if variance > 0 else None)
        for label, pred in predictions.items():
            kind, d = label.rsplit('_', 1)
            item['probes'].setdefault(d, {})[kind] = errors(radius[mask, None], pred[mask], ['radius'])['radius']
        # Nearest neighbors use the same fixed pair pool and stable file-order tie break.
        matrix = squareform(dz)
        order, _ = ranked_neighbors(matrix)
        item['neighbors'] = {str(k): dict(radius_mae=float(np.abs(radius[rows, None] - radius[rows][order[:, :k]]).mean()),
                                        mean_distance=float(np.take_along_axis(matrix, order[:, :k], axis=1).mean()))
                             for k in (5, 10, 20, 50) if k < len(rows)}
        metrics[name] = cache[cache_key] = item
    arrays = dict(test_z=z, test_pc=scores, radius=radius, relation_indices=sample,
                  **{f'mask_{k}': v for k, v in masks.items()},
                  **{f'prediction_{k}': v for k, v in predictions.items()},
                  **{f'curve_mse_{k}': v for k, v in residuals.items()})
    return metrics, arrays


def locations(arch, dataset, group, seed):
    old_group = 'E1' if group == 'E01' else group
    if arch == 'vit':
        run = Path('outputs/rsl_vit_v01') / dataset / 'formal' / group / f'seed_{seed}'
        evaluation = run / 'evaluation'
        embedding = evaluation / 'embeddings'
        scan = evaluation / 'scans'
    else:
        base = Path('outputs/rsl_stage2') / dataset
        run = (Path('outputs/rsl_v01/formal') if dataset == 'circles_v1' else base / 'formal') / old_group / f'seed_{seed}'
        evaluation = base / 'evaluation' / old_group / f'seed_{seed}'
        embedding = run / 'eval/final/embeddings' if dataset == 'circles_v1' else evaluation / 'embeddings'
        scan = base / 'scans' / old_group / f'seed_{seed}'
    return run, evaluation, embedding, scan


def flatten(value, prefix=''):
    for key, item in value.items():
        path = f'{prefix}.{key}' if prefix else key
        if isinstance(item, dict):
            yield from flatten(item, path)
        elif isinstance(item, (int, float)) and not isinstance(item, bool) and np.isfinite(item):
            yield path, float(item)


def summarize(values):
    return dict(n=len(values), mean=float(np.mean(values)), std=float(np.std(values, ddof=1)) if len(values) > 1 else None)


def write_tables(records):
    flat = []
    buckets = {}
    lookup = {}
    for record in records:
        meta = {k: record[k] for k in ('architecture', 'fit_dataset', 'group', 'seed')}
        values = dict(flatten({'subsets': record['subsets'], 'scan': record['scan_summary']}))
        lookup[(meta['architecture'], meta['fit_dataset'], meta['group'], meta['seed'])] = values
        for metric, value in values.items():
            flat.append(dict(**meta, metric=metric, value=value))
            key = (meta['architecture'], meta['fit_dataset'], meta['group'], metric)
            buckets.setdefault(key, []).append(value)
    aggregate = [dict(architecture=a, fit_dataset=d, group=g, metric=m, **summarize(v))
                 for (a, d, g, m), v in buckets.items()]
    paired = []
    for group in GROUPS:
        contrasts = [(f'vit_minus_cnn:{ds}', ('vit', ds), ('cnn', ds)) for ds in DATASETS]
        contrasts += [(f'holdout_minus_full:{arch}', (arch, DATASETS[1]), (arch, DATASETS[0])) for arch in ('cnn', 'vit')]
        for contrast, left, right in contrasts:
            differences = {}
            for seed in SEEDS:
                a, b = lookup[(*left, group, seed)], lookup[(*right, group, seed)]
                for metric in a.keys() & b.keys():
                    differences.setdefault(metric, []).append(a[metric] - b[metric])
            paired.extend(dict(contrast=contrast, group=group, metric=m, **summarize(v)) for m, v in differences.items())
    for name, rows in [('metrics', flat), ('aggregate', aggregate), ('paired', paired)]:
        with (OUT / f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    write_json(OUT / 'aggregate.json', dict(schema_version=VERSION, aggregate=aggregate, paired=paired))
    return aggregate


def plots(aggregate):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lookup = {(r['architecture'], r['fit_dataset'], r['group'], r['metric']): r for r in aggregate}
    specs = [('relation.L1.spearman', 'L1 relation Spearman'), ('relation.L2.stress', 'L2 stress'),
             ('order.kendall_oriented', 'Oriented Kendall tau-b'), ('curves.3.normalized_error', 'Cubic curve normalized MSE'),
             ('probes.128.linear.rmse', 'Linear probe radius RMSE'), ('probes.128.nonlinear.rmse', 'Nonlinear probe radius RMSE')]
    for subset in ('test_v1_train_disjoint', 'interior_13_17_v1_train_disjoint'):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
        for ax, (metric, title) in zip(axes.flat, specs):
            for j, (arch, ds, color, marker) in enumerate([('cnn', DATASETS[0], '#3676a5', 'o'), ('cnn', DATASETS[1], '#75accf', 's'),
                                                         ('vit', DATASETS[0], '#bd5828', 'o'), ('vit', DATASETS[1], '#e4a36d', 's')]):
                rows = [lookup[(arch, ds, g, f'subsets.{subset}.{metric}')] for g in GROUPS]
                ax.errorbar(np.arange(8) + (j - 1.5) * .14, [r['mean'] for r in rows], yerr=[r['std'] for r in rows],
                            color=color, marker=marker, markersize=4, linewidth=1, capsize=2,
                            label=f'{arch.upper()} / {"full" if ds == DATASETS[0] else "holdout"} train')
            ax.set_xticks(range(8), GROUPS); ax.set_title(title); ax.grid(axis='y', alpha=.2)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle(f'Identical holdout images, 3 seeds (mean ± sample SD)\n{subset}')
        fig.savefig(OUT / f'paired_{subset}.png', dpi=160); plt.close(fig)


def findings(records, aggregate, protocol):
    """Human-readable findings and numerical checks against old matched evidence."""
    reference_path = Path('outputs/rsl_stage2/metrics/matched_holdout_reference.json')
    validation = dict(reference=str(reference_path), comparisons=0, maximum_absolute_difference=0.,
                      disjoint_maximum_absolute_difference=0., differences_over_1e_5=[])
    if reference_path.exists():
        reference = read_json(reference_path)
        aliases = {'test': 'test', 'interior_13_17': 'interior',
                   'test_v1_train_disjoint': 'test_v1_train_disjoint',
                   'interior_13_17_v1_train_disjoint': 'interior_v1_train_disjoint'}
        for row in records:
            if row['architecture'] != 'cnn': continue
            key = 'controls' if row['fit_dataset'] == DATASETS[0] else 'holdout_models'
            group = 'E1' if row['group'] == 'E01' else row['group']
            prior = reference[key][group][str(row['seed'])]
            for ours, old in aliases.items():
                now, before = dict(flatten(row['subsets'][ours]['relation'])), dict(flatten(prior[old]))
                for metric in now.keys() & before.keys():
                    delta = abs(now[metric] - before[metric])
                    validation['comparisons'] += 1
                    validation['maximum_absolute_difference'] = max(validation['maximum_absolute_difference'], delta)
                    if ours.endswith('disjoint'):
                        validation['disjoint_maximum_absolute_difference'] = max(validation['disjoint_maximum_absolute_difference'], delta)
                    if delta > 1e-5:
                        validation['differences_over_1e_5'].append(dict(fit_dataset=row['fit_dataset'], group=group,
                            seed=row['seed'], subset=ours, metric=metric, difference=delta))
    else:
        validation['reference_missing'] = True
    write_json(OUT / 'reference_validation.json', validation)
    lookup = {(r['architecture'], r['fit_dataset'], r['group'], r['metric']): r for r in aggregate}
    def value(arch, ds, group, subset, field):
        row = lookup.get((arch, ds, group, f'subsets.{subset}.{field}'))
        if row is None: return '未定义（常量或退化表征）'
        return f"{row['mean']:.6g} ± {row['std']:.3g}" if row['std'] is not None else f"{row['mean']:.6g} (单次确定性拟合)"
    lines = ['冻结模型在相同留出支撑上的配对结果',
             f"全测试1000图；与v1训练像素完全相同{protocol['exact_v1_train_overlaps']}图；固定384样本池中重合{protocol['pair_subset_v1_train_overlaps']}图。",
             '每项神经结果mean ± sample SD来自种子42/43/44。所有距离关系使用固定384样本池与子集掩码的交集；预测/排序/曲线使用全部对应子集图。',
             '两训练分布共96个神经模型，传统/解析基线20种×2个训练分布，共40个冻结映射；基线无三随机种子，不把一次结果复制三次。',
             '训练拟合系数直接复用原始stage2_metrics输出，未重新训练任何编码器；PCA与Isomap用原保存模型进行样本外变换。']
    for subset in ('test_v1_train_disjoint', 'interior_13_17_v1_train_disjoint'):
        counts = protocol['subsets'][subset]
        lines.append(f"\n{subset}: 全部{counts['count']}图，关系样本{counts['relation_count']}图/{counts['relation_count']*(counts['relation_count']-1)//2}对。")
        for arch in ('cnn', 'vit'):
            for ds in DATASETS:
                lines.append(f'{arch.upper()}，训练={ds}')
                for g in GROUPS:
                    fields = [('L1 rho', 'relation.L1.spearman'), ('L2 stress', 'relation.L2.stress'),
                              ('Kendall', 'order.kendall_oriented'), ('三次曲线NMSE', 'curves.3.normalized_error'),
                              ('线性RMSE', 'probes.128.linear.rmse'), ('非线性RMSE', 'probes.128.nonlinear.rmse')]
                    lines.append(g + ': ' + '; '.join(f'{label}={value(arch, ds, g, subset, field)}' for label, field in fields))
        lines.append('同支撑传统/解析基线：')
        for ds in DATASETS:
            baselines = [r for r in records if r['architecture'] == 'baseline' and r['fit_dataset'] == ds]
            for row in baselines:
                g = row['group']; d = max(map(int, row['subsets'][subset]['probes']))
                fields = [('L1 rho', 'relation.L1.spearman'), ('L2 stress', 'relation.L2.stress'),
                          (f'线性RMSE(d={d})', f'probes.{d}.linear.rmse'), (f'非线性RMSE(d={d})', f'probes.{d}.nonlinear.rmse')]
                lines.append(f'{ds}/{g}: ' + '; '.join(f'{label}={value("baseline", ds, g, subset, field)}' for label, field in fields))
    lines.extend(['\n验证与限制：',
                  f"与旧CNN matched_holdout_reference的{validation['comparisons']}个数值逐项对照，最大绝对差={validation['maximum_absolute_difference']:.6g}，差>1e-5数量={len(validation['differences_over_1e_5'])}（详见reference_validation.json）。",
                  f"去重后子集与旧参考最大绝对差={validation['disjoint_maximum_absolute_difference']:.6g}。历史参考差异集中于CNN/v1/D01/seed44含重复图子集的k=5邻域保持率（4项，约1个邻域命中计数）；不能声称历史机器结果逐位完全相同。",
                  '窄范围复核用旧脚本channels_last模型、独立1000图推理与当前缓存逐元素一致（最大差0）；当前执行旧推理协议仍出现历史参考的上述邻域差异。故未证实是推理布局原因，历史运行环境/临界距离并列的具体来源尚无法唯一定位；去重复主结论不受影响。',
                  '全区间训练模型原本见过[12,18]半径范围；去像素重复只排除逐像素完全相同样本，不构成对全区间模型的范围外泛化。',
                  '只有3个随机种子，配对差值的标准差是跨种子离散度，不是置信区间；不将距离对当作独立重复做显著性检验。',
                  '曲线归一误差分母为各测试子集的表征方差；窄区间或近塌缩表征可能放大归一误差。',
                  '各传统基线维度不同，使用其可用完整维度；神经完整探针d=128。仅训练图像拟合的PCA/Isomap映射属于允许的传统基线，未用测试标签拟合。',
                  '线性/固定非线性探针均为训练PC逐维标准化方案，非未标准化补充方案；原始表征、完整预测、曲线逐样本残差、扫描轨迹均已保留。',
                  'scan_summary及scans/metrics.json报告同一受控半径扫描的[12,18]/[13,17]连续性、转向、远近对、边界速度与导数，不能单凭PC投影交叉断言流形自交。'])
    (OUT / 'findings.txt').write_text('\n'.join(lines), encoding='utf-8')


def baseline_transforms(dataset, test_x, scan_x):
    directory = Path('outputs/rsl_stage2') / dataset / 'evaluation/baselines'
    fitted = Path('outputs/rsl_v01/formal/baselines/models') if dataset == DATASETS[0] else directory / 'models'
    joined = np.concatenate((test_x, scan_x))
    def deliver(name, z):
        return name, directory / name, z[:len(test_x)], z[len(test_x):]
    yield deliver('pixels', joined)
    yield deliver('gray_sum', joined.sum(axis=1, dtype=np.float64)[:, None])
    for name, z in stage2_analytic(joined).items():
        yield deliver(name, z)
    pca = joblib.load(fitted / 'pca.joblib')
    z = (pca['space'].project(joined) - pca['center']) @ pca['axes']
    for d in (1, 2, 4, 8, 16, 32, 64, 128):
        yield deliver(f'pca_{d}', np.pad(z[:, :d], ((0, 0), (0, max(0, d-z.shape[1])))))
    for k in (10, 20):
        state = joblib.load(fitted / f'isomap_k{k}.joblib')
        z = np.concatenate([state['model'].transform(isomap_input(state['space'], joined[start:start+256]))
                            for start in range(0, len(joined), 256)])
        for d in (1, 2, 4):
            yield deliver(f'isomap_k{k}_d{d}', z[:, :d])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    x, files = images(Path('data/circles_radius_holdout'), 'test')
    train, _ = images(Path('data/circles_v1'), 'train')
    seen = set(pixel_hashes(train)); del train
    overlap = np.array([key in seen for key in pixel_hashes(x)])
    with Path('data/circles_radius_holdout/metadata/test.csv').open(encoding='utf-8-sig', newline='') as f:
        truth = {r['filename']: float(r['radius']) for r in csv.DictReader(f)}
    radius = np.array([truth[n] for n in files])
    masks = masks_for(radius, overlap); sample = indices(len(files), 384)
    px = {key: squareform(pdist(x[sample], metric)) for key, metric in [('L1', 'cityblock'), ('L2', 'euclidean')]}
    scan_dir = Path('outputs/rsl_stage2/circles_radius_holdout/scans/inputs')
    design = read_json(scan_dir / 'design.json')
    scan_x = np.load(scan_dir / 'images.npz')['pixels'].reshape(-1, 4096).astype(np.float32) / 255.
    protocol = dict(schema_version=VERSION, test_dataset=DATASETS[1], test_count=len(files), test_files=files,
                    exact_v1_train_overlaps=int(overlap.sum()), pair_subset_v1_train_overlaps=int(overlap[sample].sum()),
                    fixed_relation_indices=sample.tolist(), pair_seed=20261124,
                    subsets={k: dict(count=int(v.sum()), relation_count=int(v[sample].sum()),
                                     files=[files[i] for i in np.flatnonzero(v)],
                                     relation_files=[files[i] for i in sample[v[sample]]]) for k, v in masks.items()},
                    fitting='Reuse original stage2_metrics.evaluate_arrays training-only PCA/probe/curve coefficients; no refitting.',
                    curves='degree 1/2/3/5 OLS on PC1 standardized by training std; normalized error uses each test subset variance',
                    probes='OLS rcond=1e-8 or 128 fixed tanh + linear skip, seed=34194, ridge=1e-6 per train sample',
                    relation='L1/L2 pixel distances versus L2 embedding distance; full relation_metrics including kNN/trustworthiness',
                    ordering='Kendall tau-b, orientation chosen by training rank correlation; all subset rows, not only pair pool',
                    baseline_pairing='Same frozen baseline evaluated for both architectures; one deterministic fit per training dataset, not three seeds.',
                    scan='Same stored holdout scan design and pixels for every fit regime; intervals [12,18] and [13,17]',
                    group_alias={'CNN E1': 'E01'}, device=args.device)
    write_json(OUT / 'protocol.json', protocol)
    records = []

    def record(meta, source, target, z, scan_z, signature):
        if (target / 'metrics.json').exists():
            saved = read_json(target / 'metrics.json')
            if saved['source_signature'] != signature:
                raise ValueError(f'Stale holdout cache: {target}')
            records.append(saved); return
        with np.load(source / 'plot_data.npz') as fit:
            metrics, arrays = evaluate_matched(z, radius, masks, sample, px, fit)
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target / 'plot_data.npz', **arrays)
        analyze_scan(target / 'scans', scan_z, design)
        scan_metrics = read_json(target / 'scans/metrics.json')
        saved = dict(**meta, schema_version=VERSION, source_signature=signature, fit_source=str(source),
                     subsets=metrics, scan_summary=scan_metrics['trajectories'][0],
                     scan_derivative=scan_metrics['derivative'])
        write_json(target / 'metrics.json', saved); records.append(saved)
        print('Matched', target, flush=True)

    for arch in ('cnn', 'vit'):
        for dataset in DATASETS:
            for group in GROUPS:
                for seed in SEEDS:
                    run, source, embedding, scan = locations(arch, dataset, group, seed)
                    checkpoint = run / 'checkpoints/final.pt'
                    signature = dict(checkpoint=digest(checkpoint), train_fit=digest(source / 'plot_data.npz'), version=VERSION)
                    target = OUT / arch / dataset / group / f'seed_{seed}'
                    meta = dict(architecture=arch, fit_dataset=dataset, group=group, seed=seed)
                    if (target / 'metrics.json').exists():
                        record(meta, source, target, None, None, signature); continue
                    cfg = read_json(run / 'config.json')
                    if read_json(source / 'metrics.json')['checkpoint_sha256'] != signature['checkpoint']:
                        raise ValueError(f'Checkpoint/source mismatch: {run}')
                    if dataset == DATASETS[1]:
                        if read_json(embedding / 'test_files.json') != files: raise ValueError('Mismatched heldout files')
                        z = np.load(embedding / 'test.npy')
                        with np.load(scan / 'trajectory.npz') as old:
                            if not np.array_equal(old['params'], design['params']): raise ValueError('Mismatched scan inputs')
                            scan_z = old['z'].copy()
                    else:
                        target.mkdir(parents=True, exist_ok=True)
                        cached = target / 'frozen_inference.npz'
                        if cached.exists() and read_json(target / 'inference_signature.json') == signature:
                            with np.load(cached) as saved: z, scan_z = saved['test'].copy(), saved['scan'].copy()
                        else:
                            model = build_encoder(cfg).to(args.device).eval().requires_grad_(False)
                            model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True)['model'])
                            joined = extract(model, np.concatenate((x, scan_x)), args.device)
                            z, scan_z = joined[:len(x)], joined[len(x):]
                            np.savez_compressed(cached, test=z, scan=scan_z)
                            write_json(target / 'inference_signature.json', signature)
                            del model
                    record(meta, source, target, z, scan_z, signature)
    for dataset in DATASETS:
        for name, source, z, scan_z in baseline_transforms(dataset, x, scan_x):
            signature = dict(train_fit=digest(source / 'plot_data.npz'), version=VERSION)
            record(dict(architecture='baseline', fit_dataset=dataset, group=name, seed=None), source,
                   OUT / 'baselines' / dataset / name, z, scan_z, signature)
    aggregate = write_tables(records)
    plots(aggregate)
    findings(records, aggregate, protocol)
    write_json(OUT / 'results.json', dict(schema_version=VERSION, protocol='protocol.json', records=records,
                                        completed_neural=96, completed_baselines=40, missing=[]))
    print('Completed 96 neural fits and 40 baseline fits on common heldout support', flush=True)


if __name__ == '__main__':
    main()
