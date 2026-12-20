"""Per-scan evaluation of AneuLoc predictions (TopAneu Task 1 style).

For every scan and each of the 9 location groups: "is there an aneurysm of this group?"
Prediction = group label present in the predicted mask with at least --min_voxels voxels
(connected components smaller than that are dropped as noise). Ground truth = splits.csv.

Reports per group, micro, macro and per center: TP/FP/FN/TN, precision, recall, MCC,
plus scan-level "any aneurysm" detection.

usage: python evaluate_detection.py PRED_DIR SPLITS_CSV [--min_voxels 0 10 50 ...] [--out results.csv]
"""
import argparse
import glob
import math
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

GROUPS = ['ICA C1-C6', 'ICA C7 Pcom/AChA', 'ICA C7 other', 'MCA M1', 'MCA bifurcation',
          'ACA', 'Acom', 'VA-PICA', 'Posterior (BA+PCA)']


def group_sizes(path):
    """Largest connected component (voxels) per group label 1..9."""
    seg = sitk.GetArrayFromImage(sitk.ReadImage(path))
    out = np.zeros(len(GROUPS), dtype=np.int64)
    for g in range(1, len(GROUPS) + 1):
        m = seg == g
        if m.any():
            lab, n = ndimage.label(m)
            out[g - 1] = np.bincount(lab.ravel())[1:].max()
    return out


def scores(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else float('nan')
    rec = tp / (tp + fn) if tp + fn else float('nan')
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=rec, MCC=mcc)


def confusion(y, p):
    return int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((~y & ~p).sum())


def evaluate(gt, pred, label):
    rows = []
    for i, g in enumerate(GROUPS):
        rows.append(dict(level=label, group=g, n_pos=int(gt[:, i].sum()), **scores(*confusion(gt[:, i], pred[:, i]))))
    micro = scores(*confusion(gt.ravel(), pred.ravel()))
    rows.append(dict(level=label, group='MICRO', n_pos=int(gt.sum()), **micro))
    per = pd.DataFrame(rows[:-1])
    valid = per[per.n_pos > 0]  # groups with no positives have undefined recall
    rows.append(dict(level=label, group='MACRO', n_pos=int(gt.sum()),
                     precision=valid.precision.mean(), recall=valid.recall.mean(), MCC=valid.MCC.mean()))
    rows.append(dict(level=label, group='ANY aneurysm', n_pos=int(gt.any(1).sum()),
                     **scores(*confusion(gt.any(1), pred.any(1)))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pred_dir')
    ap.add_argument('splits_csv')
    ap.add_argument('--min_voxels', type=int, nargs='+', default=[0, 10, 50, 100])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.pred_dir, '*.nii.gz')))
    ids = [os.path.basename(f)[:-7] for f in files]
    df = pd.read_csv(a.splits_csv).set_index('case_id').loc[ids]
    gt = df[GROUPS].to_numpy().astype(bool)
    sizes = np.stack([group_sizes(f) for f in files])
    print(f'{len(ids)} scans, {int(gt.any(1).sum())} with aneurysm, {int(gt.sum())} positive (scan, group) pairs\n')

    all_rows = []
    pd.set_option('display.width', 200)
    for t in a.min_voxels:
        pred = sizes >= max(t, 1)
        rows = evaluate(gt, pred, 'all')
        for c in sorted(df.center.unique()):
            m = (df.center == c).to_numpy()
            rows += [r for r in evaluate(gt[m], pred[m], c) if r['group'] in ('MICRO', 'MACRO', 'ANY aneurysm')]
        for r in rows:
            r['min_voxels'] = t
        all_rows += rows
        res = pd.DataFrame(rows)
        print(f'=== min_voxels = {t} ===')
        print(res[['level', 'group', 'n_pos', 'TP', 'FP', 'FN', 'precision', 'recall', 'MCC']]
              .to_string(index=False, float_format=lambda x: f'{x:.3f}'))
        print()
    if a.out:
        pd.DataFrame(all_rows).to_csv(a.out, index=False)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
