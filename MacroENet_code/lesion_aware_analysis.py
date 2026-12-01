"""Lesion-aware analysis of illumination enhancement and curve-based correction index.

Part 1 (Waterloo, uses the expert lesion masks). For every method, each enhanced image is compared
with its original in the CIELAB color space, separately inside the lesion and in the surrounding skin:
    dL_lesion, dL_skin           mean change in lightness L* (positive = brighter)
    chroma_shift_lesion/_skin    mean chromatic change sqrt(da*^2 + db*^2), independent of lightness
    skin_uniformity_gain_%       relative reduction of the coefficient of variation of L* in the skin
                                 (positive = more uniform illumination of the surrounding skin)
    contrast_ratio               lesion-skin color contrast (Delta E76 between the mean Lab color of the
                                 lesion and of a perilesional ring) after / before enhancement
                                 (1 = contrast preserved, <1 = reduced, >1 = increased)
All images and masks are resized to 256x256, as in the NR-IQA protocol of the paper.
Each method is compared with MacroE-Net with the Wilcoxon signed-rank test (Benjamini-Hochberg FDR).

Part 2 (correction index). Without --model (default), the correction map is computed directly from
the saved MacroE-Net images: the per-pixel change in lightness Delta L* = L*(enhanced) - L*(original).
    correction_index     mean |Delta L*| (how much correction is applied)
    brightening_index    mean Delta L* (net brightening)
It needs a method called 'MacroE-Net' in --methods, and --extra entries as name=original_dir::macroenet_dir.

Part 2 with --model (alternative). The pixel-wise curve parameters r of MacroE-Net (24 maps = 8 iterations x
3 channels) show where and how much the network corrects. Because each iteration applies
x <- x - r * x * (1 - x), negative r brightens and positive r darkens, so the brightening map is -r.
    correction_index     mean |r| over pixels, iterations and channels (how much correction is applied)
    brightening_index    mean -r (net brightening)
For Waterloo, both are also computed inside the lesion and in the skin. The index is correlated
(Spearman) with the darkness and the illumination non-uniformity of the original image, which supports
its use as an automatic acquisition-quality indicator. A figure shows examples with the brightening map.

Example:
    python MacroENet_code/lesion_aware_analysis.py \
        --waterloo_dir "/path/to/waterloo_dataset/waterloo_original_zerodce_baseline/Skin Image Data Set-1/skin_data" \
        --methods EMST=/path/to/waterloo_dataset/EMST SCI=/path/to/waterloo_dataset/SCI_Results ... \
        --model /path/to/MacroE-Net_partition_0.pth --include_dir /path/to/waterloo_splits/split_0/test \
        --extra pad=/path/to/pad-ufes/originales derm7pt=/path/to/derm7pt_macro_sota/originales \
        --out_dir /path/to/lesion_aware_results
If --model is given and no method is called 'MacroE-Net', MacroE-Net outputs are computed with the model.
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr, wilcoxon
from skimage.color import rgb2lab
from scipy.ndimage import binary_dilation
from skimage.morphology import disk

SIZE = 256
RING = 15  # width (pixels at 256x256) of the perilesional ring used for the lesion-skin contrast
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
SUFFIXES = re.compile(r'(_enhanced_contrast|_enhanced\d*|_enhance|_enh|_output|_out|_result|_results|_corrected|_fake_b|_fake)$', re.I)
METRICS = ['dL_lesion', 'dL_skin', 'chroma_shift_lesion', 'chroma_shift_skin', 'skin_uniformity_gain_%', 'contrast_ratio']


# ----------------------------------------------------------------------------- utilities
def rel_key(path, root):
    rel = os.path.relpath(path, root)
    return str(Path(rel).with_suffix('')).replace(os.sep, '__').replace(' ', '_').lower()


def norm_stem(name):
    return SUFFIXES.sub('', Path(name).stem.lower())


def list_images(root):
    return [os.path.join(r, f) for r, _, fs in os.walk(root) for f in fs
            if f.lower().endswith(IMG_EXT) and '_contour' not in f.lower()]


def load_rgb(path):
    img = Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float64) / 255.0


def load_mask(path):
    m = Image.open(path).convert('L').resize((SIZE, SIZE), Image.Resampling.NEAREST)
    return np.asarray(m) > 127


def waterloo_pairs(waterloo_dir, include=None):
    """key -> (original path, mask path) for every '_orig' image with its '_contour' mask."""
    pairs = {}
    for p in list_images(waterloo_dir):
        stem = Path(p).stem
        if not stem.lower().endswith('_orig'):
            continue
        key = rel_key(p, waterloo_dir)
        if include is not None and key not in include:
            continue
        mask = None
        for ext in ('.png', '.jpg', '.bmp'):
            cand = Path(p).with_name(stem[:-5] + '_contour' + ext)
            if cand.exists():
                mask = str(cand)
                break
        if mask is not None:
            pairs[key] = (p, mask)
    return pairs


FOLDER_ALIASES = [(re.compile(r'(^|__)data_set_\d+_nm(__|$)'), r'\1notmelanoma\2'),
                  (re.compile(r'(^|__)data_set_\d+_m(__|$)'), r'\1melanoma\2')]


def method_key(p, method_dir):
    k = SUFFIXES.sub('', rel_key(p, method_dir))
    for pat, sub in FOLDER_ALIASES:
        k = pat.sub(sub, k)
    return k


def match_method(method_dir, waterloo_dir, keys, token=None):
    """key -> enhanced image path. Tries the mirrored relative path, then the last two path parts
    (e.g. dermquest__d9_orig), then the file name alone; ambiguous names are skipped.
    token: only files whose name contains it (e.g. 'enhanced5'); by default 'enhanced' if present."""
    tails = {1: {}, 2: {}}
    for k in keys:
        parts = k.split('__')
        for n in (1, 2):
            tails[n].setdefault('__'.join(parts[-n:]), []).append(k)
    out, ambiguous = {}, 0
    files = list_images(method_dir)
    if token:
        files = [p for p in files if token.lower() in Path(p).stem.lower()]
    else:
        enhanced = [p for p in files if 'enhanced' in Path(p).stem.lower()]
        if enhanced:  # folders that also hold the originals (e.g. Zero-DCE-normal)
            files = enhanced
    for p in files:
        k = method_key(p, method_dir)
        if k in keys:
            out[k] = p
            continue
        parts = k.split('__')
        found = None
        for n in (2, 1):
            cands = tails[n].get('__'.join(parts[-n:]), [])
            if len(cands) == 1:
                found = cands[0]
                break
            if len(cands) > 1:
                break
        if found is not None:
            out[found] = p
        else:
            ambiguous += 1
    return out, ambiguous


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[order] = np.minimum(ranked, 1.0)
    q[ok] = tmp
    return q


# ----------------------------------------------------------------------------- part 1
def lesion_metrics(orig, enh, mask):
    lab_o, lab_e = rgb2lab(orig), rgb2lab(enh)
    les = mask
    skin = ~mask
    ring = binary_dilation(mask, structure=disk(RING)) & ~mask
    if les.sum() < 20 or skin.sum() < 20 or ring.sum() < 20:
        return None
    d = lab_e - lab_o
    chroma = np.sqrt(d[..., 1] ** 2 + d[..., 2] ** 2)
    cv_o = lab_o[..., 0][skin].std() / max(lab_o[..., 0][skin].mean(), 1e-6)
    cv_e = lab_e[..., 0][skin].std() / max(lab_e[..., 0][skin].mean(), 1e-6)
    c_o = np.linalg.norm(lab_o[les].mean(0) - lab_o[ring].mean(0))
    c_e = np.linalg.norm(lab_e[les].mean(0) - lab_e[ring].mean(0))
    return {
        'dL_lesion': d[..., 0][les].mean(),
        'dL_skin': d[..., 0][skin].mean(),
        'chroma_shift_lesion': chroma[les].mean(),
        'chroma_shift_skin': chroma[skin].mean(),
        'skin_uniformity_gain_%': 100 * (cv_o - cv_e) / max(cv_o, 1e-6),
        'contrast_ratio': c_e / max(c_o, 1e-6),
        # descriptors of the original image (used in part 2)
        'orig_L_mean': lab_o[..., 0].mean(),
        'orig_skin_L_cv': cv_o,
    }


# ----------------------------------------------------------------------------- part 2
def load_model(path):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import util.model as model_utils
    net = model_utils.enhance_net_nopool()
    state = torch.load(path, map_location='cpu')
    net.load_state_dict({k.replace('module.', ''): v for k, v in state.items()})
    return net.eval()


def run_model(net, rgb, device):
    import torch
    with torch.no_grad():
        x = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0).to(device)
        _, enh, r = net(x)
    return enh[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy().astype(np.float64), r[0].cpu().numpy()


def beta_stats(r, mask=None):
    out = {'correction_index': np.abs(r).mean(), 'brightening_index': (-r).mean()}
    if mask is not None:
        a = np.abs(r).mean(0)
        b = (-r).mean(0)
        out.update({'correction_lesion': a[mask].mean(), 'correction_skin': a[~mask].mean(),
                    'brightening_lesion': b[mask].mean(), 'brightening_skin': b[~mask].mean()})
    return out


def dl_map(orig, enh):
    return rgb2lab(enh)[..., 0] - rgb2lab(orig)[..., 0]


def map_stats(bmap, mask=None):
    out = {'correction_index': np.abs(bmap).mean(), 'brightening_index': bmap.mean()}
    if mask is not None:
        out.update({'correction_lesion': np.abs(bmap[mask]).mean(), 'correction_skin': np.abs(bmap[~mask]).mean(),
                    'brightening_lesion': bmap[mask].mean(), 'brightening_skin': bmap[~mask].mean()})
    return out


def global_descriptors(rgb):
    L = rgb2lab(rgb)[..., 0]
    return {'orig_L_mean': L.mean(), 'orig_L_cv': L.std() / max(L.mean(), 1e-6)}


def plot_examples(examples, out_path, cbar_label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from skimage.segmentation import find_boundaries
    n = len(examples)
    vmax = max(np.percentile(np.abs(e['bmap']), 99.5) for e in examples)
    neg = np.mean([(e['bmap'] < -1).mean() for e in examples])
    sequential = neg < 0.02  # almost no darkening: use a sequential map from 0
    panel = 3.0
    fig = plt.figure(figsize=(panel * n + 0.6, panel * 3 + 0.9))
    gs = gridspec.GridSpec(4, n, height_ratios=[1, 1, 1, 0.06], hspace=0.04, wspace=0.03,
                           left=0.6 / (panel * n + 0.6), right=0.995, top=0.95, bottom=0.07)
    for j, e in enumerate(examples):
        edge = find_boundaries(e['mask'], mode='outer')
        axs = [fig.add_subplot(gs[i, j]) for i in range(3)]
        show = e['orig'].copy()
        show[edge] = [0.0, 0.9, 1.0]
        axs[0].imshow(show)
        axs[1].imshow(e['enh'])
        if sequential:
            im = axs[2].imshow(np.clip(e['bmap'], 0, None), cmap='magma', vmin=0, vmax=vmax)
        else:
            im = axs[2].imshow(e['bmap'], cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        axs[2].contour(e['mask'], levels=[0.5], colors='c' if sequential else 'k', linewidths=1.0)
        axs[0].set_title(f"Correction index {e['index']:.1f}", fontsize=13, pad=4)
        for ax in axs:
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        if j == 0:
            row3 = r'Brightening $\Delta L^*$' if sequential else r'Lightness change $\Delta L^*$'
            for ax, lab in zip(axs, ['Original', 'MacroE-Net', row3]):
                ax.set_ylabel(lab, fontsize=13, labelpad=6)
    cax = fig.add_subplot(gs[3, :])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.ax.tick_params(labelsize=11)
    cb.outline.set_linewidth(0.5)
    cb.set_label(r'$\Delta L^*$' if sequential else cbar_label, fontsize=12, labelpad=2)
    fig.savefig(out_path, dpi=300)
    fig.savefig(str(out_path).replace('.png', '.pdf'))
    plt.close(fig)


def plot_profiles(examples, out_path, ref_name='Zero-DCE', bdf=None, picks=None):
    """One row per example: original with the profile line, MacroE-Net, brightening map and the
    lightness profile L* along the line (original, MacroE-Net and, if available, a reference method)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from skimage.segmentation import find_boundaries
    n = len(examples)
    vmax = max(np.percentile(np.clip(e['bmap'], 0, None), 99.5) for e in examples)
    with_summary = bdf is not None and picks is not None
    h_rows = 3.3 * n + (4.3 if with_summary else 0)
    fig = plt.figure(figsize=(15.5, h_rows + 0.6))
    outer = gridspec.GridSpec(2 if with_summary else 1, 1, figure=fig,
                              height_ratios=[3.3 * n, 4.3] if with_summary else [1], hspace=0.16,
                              left=0.03, right=0.99, top=0.97, bottom=0.06)
    gs = gridspec.GridSpecFromSubplotSpec(n, 6, subplot_spec=outer[0], width_ratios=[1, 1, 1, 0.05, 0.32, 1.9],
                                          wspace=0.06, hspace=0.12)
    for i, e in enumerate(examples):
        mask = e['mask']
        ys, xs = np.nonzero(mask)
        row = int(round(ys.mean()))
        edge = find_boundaries(mask, mode='outer')
        a0, a1, a2 = (fig.add_subplot(gs[i, c]) for c in range(3))
        show = e['orig'].copy()
        show[edge] = [0.0, 0.9, 1.0]
        a0.imshow(show)
        a1.imshow(e['enh'])
        im = a2.imshow(np.clip(e['bmap'], 0, None), cmap='magma', vmin=0, vmax=vmax)
        a2.contour(mask, levels=[0.5], colors='c', linewidths=1.0)
        for ax in (a0, a1, a2):
            ax.axhline(row, color='w', ls='--', lw=1.3)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        a0.text(-0.04, 0.5, str(i + 1), transform=a0.transAxes, ha='right', va='center', fontsize=16,
                fontweight='bold', bbox=dict(boxstyle='circle,pad=0.25', fc='white', ec='k', lw=1))
        if i == 0:
            a0.set_title('Original', fontsize=14)
            a1.set_title('MacroE-Net', fontsize=14)
            a2.set_title(r'Brightening $\Delta L^*$', fontsize=14)
        cax = fig.add_subplot(gs[i, 3])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=10)
        ap = fig.add_subplot(gs[i, 5])
        x = np.arange(mask.shape[1])
        les = mask[row]
        # shade the lesion span along the line
        on = np.flatnonzero(np.diff(np.r_[0, les.astype(int), 0]))
        for a, b in zip(on[::2], on[1::2]):
            ap.axvspan(a, b - 1, color='0.88', zorder=0, label='Lesion' if a == on[0] else None)
        L = lambda img: rgb2lab(img)[row, :, 0]
        ap.plot(x, L(e['orig']), color='0.25', lw=1.6, label='Original')
        if e.get('ref') is not None:
            ap.plot(x, L(e['ref']), color='#2166ac', lw=1.3, ls='--', label=ref_name)
        ap.plot(x, L(e['enh']), color='#d6604d', lw=1.8, label='MacroE-Net')
        ap.set_xlim(0, mask.shape[1] - 1)
        ap.set_ylim(0, 100)
        ap.set_ylabel(r'$L^*$ along the line', fontsize=12)
        ap.tick_params(labelsize=10)
        ap.spines[['top', 'right']].set_visible(False)
        if i == n - 1:
            ap.set_xlabel('Horizontal position (pixels)', fontsize=12)
        else:
            ap.set_xticklabels([])
        if i == 0:
            ap.legend(fontsize=10, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
    if with_summary:
        from scipy.stats import spearmanr as _sp
        gb = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.22)
        b1, b2 = fig.add_subplot(gb[0]), fig.add_subplot(gb[1])
        styles = {'pad': ('PAD-UFES-20', '#9ecae1', 6), 'derm7pt': ('Derm7pt', '#bcbddc', 8),
                  'waterloo': ('Waterloo', '#3B6FB6', 16)}
        for ds in ('pad', 'derm7pt', 'waterloo'):
            g = bdf[bdf.dataset == ds]
            if g.empty:
                continue
            name, col, sz = styles.get(ds, (ds, 'grey', 8))
            rho = _sp(g['orig_L_mean'], g['correction_index']).correlation
            b1.scatter(g['orig_L_mean'], g['correction_index'], s=sz, c=col, alpha=0.7, lw=0,
                       label=f'{name} ($\\rho$ = {rho:.2f})')
        w = bdf[bdf.dataset == 'waterloo'].set_index('image')
        for i, k in enumerate(picks):
            if k in w.index:
                for ax, x, y in ((b1, w.loc[k, 'orig_L_mean'], w.loc[k, 'correction_index']),
                                 (b2, w.loc[k, 'brightening_skin'], w.loc[k, 'brightening_lesion'])):
                    ax.scatter(x, y, s=150, facecolor='white', edgecolor='k', lw=1.2, zorder=5)
                    ax.text(x, y, str(i + 1), ha='center', va='center', fontsize=10, fontweight='bold', zorder=6)
        b1.set_xlabel('Mean lightness $L^*$ of the original image', fontsize=12)
        b1.set_ylabel('Correction index (mean $|\\Delta L^*|$)', fontsize=12)
        b1.legend(fontsize=10, frameon=False, markerscale=1.5)
        b1.set_title('Correction adapts to the exposure of each image', fontsize=13)
        if 'brightening_lesion' in w:
            b2.scatter(w['brightening_skin'], w['brightening_lesion'], s=16, c='#3B6FB6', alpha=0.7, lw=0)
            lo = min(w['brightening_skin'].min(), w['brightening_lesion'].min()) - 2
            hi = max(w['brightening_skin'].max(), w['brightening_lesion'].max()) + 2
            b2.plot([lo, hi], [lo, hi], 'k--', lw=1)
            b2.set_xlim(lo, hi); b2.set_ylim(lo, hi)
            frac = (w['brightening_lesion'] > w['brightening_skin']).mean() * 100
            b2.text(0.03, 0.97, f'{frac:.0f}% of images above the diagonal', transform=b2.transAxes,
                    va='top', fontsize=11)
        b2.set_xlabel('Brightening in the skin (mean $\\Delta L^*$)', fontsize=12)
        b2.set_ylabel('Brightening in the lesion (mean $\\Delta L^*$)', fontsize=12)
        b2.set_title('Lesions are brightened more than the skin (Waterloo)', fontsize=13)
        for ax in (b1, b2):
            ax.tick_params(labelsize=10)
            ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out_path, dpi=300)
    fig.savefig(str(out_path).replace('.png', '.pdf'))
    plt.close(fig)


def plot_candidates(cands, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries
    n = len(cands)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(3.2 * cols, 3.4 * rows * 2))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis('off')
    for i, c in enumerate(cands):
        r, col = 2 * (i // cols), i % cols
        edge = find_boundaries(c['mask'], mode='outer')
        show = c['orig'].copy()
        show[edge] = [0.0, 0.9, 1.0]
        axes[r, col].imshow(show)
        axes[r, col].set_title(f"{c['key']}\nindex {c['index']:.1f}", fontsize=8)
        axes[r + 1, col].imshow(c['enh'])
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def plot_boxplots(df, out_path, order):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    show = [('chroma_shift_lesion', 'Chromatic shift in the lesion\n(lower = better color fidelity)'),
            ('skin_uniformity_gain_%', 'Skin illumination uniformity gain (%)\n(higher = more uniform)'),
            ('contrast_ratio', 'Lesion-skin contrast ratio\n(1 = preserved)')]
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, (m, title) in zip(axes, show):
        data = [df.loc[df.method == meth, m].dropna().values for meth in order]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, meth in zip(bp['boxes'], order):
            patch.set_facecolor('#1b7837' if meth == 'MacroE-Net' else '#d9d9d9')
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(order, rotation=45, ha='right', fontsize=13)
        ax.set_title(title, fontsize=14)
        ax.tick_params(axis='y', labelsize=12)
        if m == 'contrast_ratio':
            ax.axhline(1, color='k', lw=1, ls='--')
        if m == 'skin_uniformity_gain_%':
            ax.axhline(0, color='k', lw=1, ls='--')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=200)
    fig.savefig(str(out_path).replace('.png', '.pdf'), bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--waterloo_dir', required=True)
    parser.add_argument('--methods', nargs='*', default=[], help='name=folder[@token] with the Waterloo images enhanced by each method; '
                             'token keeps only files whose name contains it (e.g. MacroE-Net=.../Zero-DCE@enhanced5)')
    parser.add_argument('--model', default=None, help='MacroE-Net weights (.pth) for the curve-parameter analysis')
    parser.add_argument('--include_dir', default=None,
                        help='Optional split_k/test folder from make_waterloo_splits: analyse only those images')
    parser.add_argument('--extra', nargs='*', default=[],
                        help='Datasets without masks (index only): name=original_dir::macroenet_dir '
                             '(or name=original_dir with --model)')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--n_examples', type=int, default=4)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--examples', nargs='*', default=None,
                        help='Image keys for the example figure (see correction_candidates.png); default: quantiles')
    parser.add_argument('--n_candidates', type=int, default=20)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    include = None
    if args.include_dir:
        include = {Path(f).stem.lower().replace(' ', '_') for f in os.listdir(args.include_dir)}
    pairs = waterloo_pairs(args.waterloo_dir, include)
    print(f'Waterloo: {len(pairs)} images with lesion mask')

    net, device = None, 'cpu'
    if args.model:
        import torch
        device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
        net = load_model(args.model).to(device)

    # ---- Part 1
    cache = {k: (load_rgb(o), load_mask(m)) for k, (o, m) in pairs.items()}
    rows, beta_rows, model_out, mac_maps, method_paths = [], [], {}, {}, {}
    if net is not None:
        for k, (orig, mask) in cache.items():
            enh, r = run_model(net, orig, device)
            model_out[k] = (enh, r)
            row = {'dataset': 'waterloo', 'image': k, **beta_stats(r, mask)}
            row.update({kk: vv for kk, vv in (lesion_metrics(orig, enh, mask) or {}).items()
                        if kk in ('orig_L_mean', 'orig_skin_L_cv')})
            beta_rows.append(row)

    methods = dict(item.split('=', 1) for item in args.methods)
    if net is not None and 'MacroE-Net' not in methods:
        methods['MacroE-Net'] = None
    for name, folder in methods.items():
        if folder is None:
            enh_paths = {k: None for k in cache}
        else:
            token = None
            if '@' in folder:
                folder, token = folder.rsplit('@', 1)
            enh_paths, amb = match_method(folder, args.waterloo_dir, set(cache), token)
            print(f'{name}: {len(enh_paths)} images matched ({amb} ambiguous names skipped)')
        method_paths[name] = enh_paths
        for k, p in enh_paths.items():
            orig, mask = cache[k]
            enh = model_out[k][0] if p is None else load_rgb(p)
            if name == 'MacroE-Net' and p is not None and net is None:
                bmap = dl_map(orig, enh)
                mac_maps[k] = (enh, bmap)
                row = {'dataset': 'waterloo', 'image': k, **map_stats(bmap, mask)}
                row.update({kk: vv for kk, vv in (lesion_metrics(orig, enh, mask) or {}).items()
                            if kk in ('orig_L_mean', 'orig_skin_L_cv')})
                beta_rows.append(row)
            m = lesion_metrics(orig, enh, mask)
            if m is not None:
                rows.append({'method': name, 'image': k, **{kk: m[kk] for kk in METRICS}})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out / 'lesion_metrics_per_image.csv', index=False)
        present = set(df.method)
        order = [m for m in methods if m != 'MacroE-Net' and m in present] + (['MacroE-Net'] if 'MacroE-Net' in present else [])
        summ = df.groupby('method')[METRICS].agg(['median', lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
        summ.columns = [f'{a}_{"median" if b == "median" else ("q1" if b == "<lambda_0>" else "q3")}' for a, b in summ.columns]
        summ = summ.loc[order]
        summ.to_csv(out / 'lesion_summary.csv')
        print('\nMedian per method (Waterloo, lesion-aware metrics)')
        print(df.groupby('method')[METRICS].median().loc[order].round(3).to_string())
        if 'MacroE-Net' in order:
            ref = df[df.method == 'MacroE-Net'].set_index('image')
            tests = []
            for name in order:
                if name == 'MacroE-Net':
                    continue
                other = df[df.method == name].set_index('image')
                common = ref.index.intersection(other.index)
                for m in METRICS:
                    a, b = ref.loc[common, m], other.loc[common, m]
                    try:
                        p = wilcoxon(a, b).pvalue
                    except ValueError:
                        p = np.nan
                    tests.append({'method': name, 'metric': m, 'n': len(common),
                                  'median_macroenet': a.median(), 'median_method': b.median(), 'p': p})
            if tests:
                tests = pd.DataFrame(tests)
                tests['p_fdr'] = bh_fdr(tests['p'].values)
                tests.to_csv(out / 'lesion_wilcoxon_vs_macroenet.csv', index=False)
        plot_boxplots(df, out / 'lesion_aware_boxplots.png', order)
        print(f'\nSaved: {out / "lesion_summary.csv"}, {out / "lesion_aware_boxplots.png"}')

    # ---- Part 2
    if net is not None or mac_maps:
        for item in args.extra:
            name, folder = item.split('=', 1)
            if '::' in folder:
                folder, enh_folder = folder.split('::', 1)
                enh_by_stem = {}
                for p in list_images(enh_folder):
                    enh_by_stem.setdefault(norm_stem(p), []).append(p)
            elif net is None:
                print(f'{name}: skipped (give name=original_dir::macroenet_dir)')
                continue
            files = list_images(folder)
            n_ok = 0
            for p in files:
                rgb = load_rgb(p)
                if net is not None:
                    _, r = run_model(net, rgb, device)
                    stats = beta_stats(r)
                else:
                    cand = enh_by_stem.get(norm_stem(p), [])
                    if len(cand) != 1:
                        continue
                    stats = map_stats(dl_map(rgb, load_rgb(cand[0])))
                n_ok += 1
                beta_rows.append({'dataset': name, 'image': Path(p).stem, **stats, **global_descriptors(rgb)})
            print(f'{name}: correction index computed on {n_ok} of {len(files)} images')
        bdf = pd.DataFrame(beta_rows)
        bdf.to_csv(out / 'correction_index_per_image.csv', index=False)
        corr = []
        for ds, g in bdf.groupby('dataset'):
            for idx in ('correction_index', 'brightening_index'):
                for desc in ('orig_L_mean', 'orig_skin_L_cv', 'orig_L_cv'):
                    if desc in g and g[desc].notna().sum() > 10:
                        rho, p = spearmanr(g[idx], g[desc], nan_policy='omit')
                        corr.append({'dataset': ds, 'index': idx, 'descriptor': desc, 'n': int(g[desc].notna().sum()),
                                     'spearman_rho': rho, 'p': p})
        corr = pd.DataFrame(corr)
        corr.to_csv(out / 'correction_index_correlations.csv', index=False)
        print('\nSpearman correlation between the correction index and the original image')
        print(corr.round(3).to_string(index=False))
        w = bdf[bdf.dataset == 'waterloo']
        if 'correction_lesion' in w:
            p_cl = wilcoxon(w['correction_lesion'], w['correction_skin']).pvalue if len(w) > 10 else np.nan
            print(f"\nWaterloo: correction in lesion (median {w['correction_lesion'].median():.4f}) vs skin "
                  f"(median {w['correction_skin'].median():.4f}), Wilcoxon p = {p_cl:.2e}")
            # examples at evenly spaced quantiles of the correction index (objective selection)
            ws = w.sort_values('correction_index').reset_index(drop=True)
            qs = np.linspace(0.1, 0.95, args.n_examples)
            if args.examples:
                picks = [k for k in args.examples if k in cache]
                missing = [k for k in args.examples if k not in cache]
                if missing:
                    print(f'Examples not found (check the names in correction_candidates.png): {missing}')
                picks = sorted(picks, key=lambda k: float(w.loc[w.image == k, 'correction_index'].iloc[0]))
            else:
                picks = [ws.iloc[int(q * (len(ws) - 1))]['image'] for q in qs]
            # candidate sheet: images at evenly spaced positions of the correction index
            cand_keys = [ws.iloc[int(q * (len(ws) - 1))]['image'] for q in np.linspace(0.02, 0.98, args.n_candidates)]
            cands = []
            for k in dict.fromkeys(cand_keys):
                orig, mask = cache[k]
                enh = model_out[k][0] if net is not None else mac_maps[k][0]
                cands.append({'key': k, 'orig': orig, 'enh': enh, 'mask': mask,
                              'index': float(w.loc[w.image == k, 'correction_index'].iloc[0])})
            plot_candidates(cands, out / 'correction_candidates.png')
            examples = []
            for k in picks:
                orig, mask = cache[k]
                if net is not None:
                    enh, r = model_out[k]
                    bmap, idx = (-r).mean(0), float(np.abs(r).mean())
                else:
                    enh, bmap = mac_maps[k]
                    idx = float(np.abs(bmap).mean())
                examples.append({'orig': orig, 'enh': enh, 'mask': mask, 'bmap': bmap, 'index': idx})
            label = ('Mean curve parameter $-r$ (darkening < 0 < brightening)' if net is not None
                     else 'Lightness change $\\Delta L^*$ (darkening < 0 < brightening)')
            plot_examples(examples, out / 'correction_maps_examples.png', label)
            ref_paths = method_paths.get('Zero-DCE', {})
            for e, k in zip(examples, picks):
                e['ref'] = load_rgb(ref_paths[k]) if ref_paths.get(k) else None
            plot_profiles(examples, out / 'correction_profiles.png', bdf=bdf, picks=picks)
            print(f'Profile figure: {out / "correction_profiles.png"}')
            print(f'Examples in the figure: {picks}')
            print(f'Candidate sheet: {out / "correction_candidates.png"}')


if __name__ == '__main__':
    main()
