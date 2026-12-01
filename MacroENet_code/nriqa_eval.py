"""NR-IQA evaluation of enhanced images (protocol of Table 4 of the paper).

For every method folder, each enhanced image is matched to its original image, both are resized
to 256x256 (LANCZOS), and the 13 NR-IQA metrics are computed with pyiqa 0.1.13 (LOD with the exact
permutation-based formulation of Eq. 3, comparing the enhanced image with its original).
Results are saved per image (CSV, cached) and summarized as mean +- standard deviation.
If one of the methods is called 'MacroE-Net', every other method is compared with it with the
Wilcoxon signed-rank test on paired images and Benjamini-Hochberg FDR correction (alpha = 0.05),
and a LaTeX block in the format of Table 4 is written.

Matching enhanced -> original: by relative path (mirrored folders); otherwise
by file name after removing common suffixes ('_enhanced', '_output', '_result', ...).

Waterloo: use --include_dir /path/to/waterloo_splits to keep only images that belong to the
test set of at least one partition (the images evaluated in the paper).

Example (PAD-UFES-20):
    python MacroENet_code/nriqa_eval.py --dataset pad --originals /path/to/pad-ufes/originales \
        --methods MacroE-Net=/path/to/pad-ufes/MacroE-Net Zero-DCE=/path/to/pad-ufes/Zero-DCE \
        --out_dir /path/to/nriqa_results --gpu 0
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyiqa
import torch
from PIL import Image
from scipy.stats import wilcoxon

from util.Myloss import LOD_Metric

METRICS = [  # (column, pyiqa name or None for LOD, higher is better)
    ('Entropy', 'entropy', True), ('LOD', None, False), ('BRISQUE', 'brisque', False),
    ('CLIP-IQA', 'clipiqa', True), ('HYPER-IQA', 'hyperiqa', True), ('IL-NIQE', 'ilniqe', False),
    ('LIQE', 'liqe', True), ('MANIQA', 'maniqa', True), ('MUSIQ', 'musiq', True),
    ('NIQE', 'niqe', False), ('NRQM', 'nrqm', True), ('PI', 'pi', False), ('Q-Align', 'qalign', True),
]
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
SUFFIXES = re.compile(r'(_enhanced|_enhance|_enh|_output|_out|_result|_results|_corrected|_fake_B|_fake)$', re.I)
SIZE = 256


def norm_stem(name):
    return SUFFIXES.sub('', Path(name).stem).lower()


def rel_key(path, root):
    """Key of an image from its path relative to the root (same convention as make_waterloo_splits)."""
    rel = os.path.relpath(path, root)
    return str(Path(rel).with_suffix('')).replace(os.sep, '__').replace(' ', '_').lower()


def list_images(root):
    return [os.path.join(r, f) for r, _, fs in os.walk(root) for f in fs
            if f.lower().endswith(IMG_EXT) and '_contour' not in f]


def match(method_dir, originals_dir):
    orig = list_images(originals_dir)
    by_rel = {rel_key(p, originals_dir): p for p in orig}
    by_stem = {}
    for p in orig:
        by_stem.setdefault(norm_stem(p), []).append(p)
    pairs, unmatched = {}, 0
    for p in list_images(method_dir):
        k = rel_key(p, method_dir)
        k_clean = SUFFIXES.sub('', k)
        if k_clean in by_rel:
            pairs[k_clean] = (p, by_rel[k_clean])
            continue
        cands = by_stem.get(norm_stem(p), [])
        if len(cands) == 1:
            pairs[rel_key(cands[0], originals_dir)] = (p, cands[0])
        else:
            unmatched += 1
    return pairs, unmatched


def load(path, device):
    img = Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(img) / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(device)


@torch.no_grad()
def score(pairs, metrics, lod, device, csv_path):
    done = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(columns=['image'])
    have = set(done['image'].astype(str))
    rows = []
    for i, (key, (enh_p, org_p)) in enumerate(sorted(pairs.items()), 1):
        if key in have:
            continue
        enh, org = load(enh_p, device), load(org_p, device)
        row = {'image': key, 'LOD': lod(org, enh).item()}
        for col, name, _ in METRICS:
            if name is None:
                continue
            try:
                row[col] = float(metrics[name](enh).item())
            except Exception as exc:
                print(f'  {col} failed on {key}: {exc}')
                row[col] = np.nan
        rows.append(row)
        if len(rows) % 100 == 0:
            pd.concat([done, pd.DataFrame(rows)]).to_csv(csv_path, index=False)
            print(f'  {i}/{len(pairs)}')
    out = pd.concat([done, pd.DataFrame(rows)]) if rows else done
    out.to_csv(csv_path, index=False)
    return out


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[order] = np.minimum(ranked, 1.0)
    q[ok] = tmp
    return q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--originals', required=True)
    parser.add_argument('--methods', nargs='+', required=True, help='name=folder')
    parser.add_argument('--include_dir', default=None,
                        help='Folder of waterloo_splits: keep only images in at least one split_k/test')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}')
    out = Path(args.out_dir) / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    include = None
    if args.include_dir:
        include = set()
        for split in Path(args.include_dir).glob('split_*/test'):
            include |= {Path(f).stem.lower().replace(' ', '_') for f in os.listdir(split)}
        print(f'{len(include)} Waterloo images belong to at least one test set')

    metrics = {n: pyiqa.create_metric(n, device=device) for _, n, _ in METRICS if n is not None}
    lod = LOD_Metric()

    results = {}
    for item in args.methods:
        name, folder = item.split('=', 1)
        pairs, unmatched = match(folder, args.originals)
        if include is not None:
            pairs = {k: v for k, v in pairs.items() if k in include}
        print(f'{name}: {len(pairs)} images matched to their originals ({unmatched} not matched)')
        results[name] = score(pairs, metrics, lod, device, out / f'per_image_{name}.csv').set_index('image')

    cols = [c for c, _, _ in METRICS]
    summary = pd.DataFrame({m: df[cols].mean() for m, df in results.items()}).T
    sd = pd.DataFrame({m: df[cols].std() for m, df in results.items()}).T
    summary.to_csv(out / 'summary_mean.csv')
    sd.to_csv(out / 'summary_sd.csv')
    print('\nMean NR-IQA scores')
    print(summary.round(3).to_string())

    if 'MacroE-Net' in results:
        ref = results['MacroE-Net']
        tests = []
        for m, df in results.items():
            if m == 'MacroE-Net':
                continue
            common = ref.index.intersection(df.index)
            for c in cols:
                a, b = ref.loc[common, c], df.loc[common, c]
                ok = a.notna() & b.notna()
                try:
                    p = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() > 0 else np.nan
                except ValueError:
                    p = np.nan
                tests.append({'method': m, 'metric': c, 'n': int(ok.sum()), 'p': p})
        tests = pd.DataFrame(tests)
        tests['p_fdr'] = bh_fdr(tests['p'].values)
        tests.to_csv(out / 'wilcoxon_vs_macroenet.csv', index=False)

        sig = {(r.method, r.metric): (r.p_fdr < 0.05) for r in tests.itertuples()}
        arrows = {c: ('\\textuparrow{}' if h else '\\textdownarrow{}') for c, _, h in METRICS}
        best = {c: (summary[c].idxmax() if h else summary[c].idxmin()) for c, _, h in METRICS}
        lines = []
        for c in cols:
            cells = []
            for m in summary.index:
                txt = f'{summary.loc[m, c]:.3f}$\\pm${sd.loc[m, c]:.3f}'
                if m == best[c]:
                    txt = f'\\textbf{{{txt}}}'
                if sig.get((m, c), False):
                    txt += '$^{*}$'
                cells.append(txt)
            lines.append(f'{c} {arrows[c]} & ' + ' & '.join(cells) + ' \\\\')
        with open(out / 'table_rows.tex', 'w') as f:
            f.write('% Columns: ' + ' & '.join(summary.index) + '\n' + '\n'.join(lines) + '\n')
        print(f'\nWilcoxon tests: {out / "wilcoxon_vs_macroenet.csv"}')
        print(f'LaTeX rows: {out / "table_rows.tex"}')


if __name__ == '__main__':
    main()
