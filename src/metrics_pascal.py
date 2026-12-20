"""PASCAL3D+ evaluation metrics (ported from the RobustRotReg repo).

The protocol used by the object-rotation literature is:
  * per-class MEDIAN angular error, then the mean over the 12 classes
    -> "Mean Median"
  * Acc@30 / Acc@15 / Acc@7.5 = fraction of samples below the threshold,
    averaged over classes
`angle_error` is the geodesic angle between two rotation matrices in degrees.
"""

import math

import numpy as np
import torch

from src.fisher.fisher_utils import batch_torch_A_to_R


def angle_error_deg(R1, R2, eps=1e-7):
    """Geodesic angle (degrees) between batches of rotations, shape (...)."""
    m = R1.transpose(-2, -1) @ R2
    tr = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    cos = ((tr - 1) / 2).clamp(-1 + eps, 1 - eps)
    return torch.acos(cos) * 180.0 / math.pi


def mean_median_and_acc(errors, class_ids, n_classes, return_per_class=False):
    """Mean over classes of the per-class median error, plus accuracy at 30/15/7.5.

    errors    : 1-D array/tensor of angular errors in degrees
    class_ids : 1-D array/tensor of class indices (1..n_classes)
    """
    errors = np.asarray(errors, dtype=np.float64).reshape(-1)
    class_ids = np.asarray(class_ids).reshape(-1)

    medians, a30, a15, a75 = [], [], [], []
    per_class = {}
    for c in range(1, n_classes + 1):
        mask = class_ids == c
        if not np.any(mask):
            continue
        v = errors[mask]
        med = float(np.median(v))
        medians.append(med)
        a30.append(float(np.mean(v < 30)))
        a15.append(float(np.mean(v < 15)))
        a75.append(float(np.mean(v < 7.5)))
        per_class[c] = dict(n=int(mask.sum()), median=med,
                            acc30=float(np.mean(v < 30)), acc15=float(np.mean(v < 15)),
                            acc75=float(np.mean(v < 7.5)))

    if not medians:
        out = dict(mean_median=float('nan'), acc30=float('nan'),
                   acc15=float('nan'), acc7_5=float('nan'), n=0)
        return (out, per_class) if return_per_class else out

    out = dict(mean_median=float(np.mean(medians)),
               acc30=float(np.mean(a30)),
               acc15=float(np.mean(a15)),
               acc7_5=float(np.mean(a75)),
               n=int(errors.size))
    return (out, per_class) if return_per_class else out


@torch.no_grad()
def evaluate_pascal(model, loader, crit, gpu, loss_type='Geodesic', emb_dim=0, limit=0,
                    n_classes=13, verbose=False):
    """Single-view evaluation of a Pascal3D+ model.

    Returns a dict with mean_median / acc30 / acc15 / acc7_5 (all-samples), the
    same numbers on the "easy" subset (non-occluded, non-truncated, non-difficult)
    and the mean loss. The mean median is what `train.py` uses to pick best.pth.
    """
    model.eval()
    errs, cls_ids, hard_flags = [], [], []
    loss_sum, n_batch = 0.0, 0

    for bi, (images, r_label, extra, _) in enumerate(loader):
        if limit and bi >= limit:
            break
        images = images.cuda(gpu, non_blocking=True)
        r_label = r_label.cuda(gpu).float()
        class_idx = extra[:, 0].long().cuda(gpu)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(images, class_idx) if emb_dim > 0 else model(images)
        out = out.float()

        loss = crit(r_label, out)
        loss_sum += loss.item()
        n_batch += 1

        R_pred = batch_torch_A_to_R(out.view(-1, 3, 3)) if loss_type == 'Fisher' else out
        errs.append(angle_error_deg(R_pred, r_label).cpu())
        cls_ids.append(extra[:, 0].long())
        hard_flags.append(extra[:, 1].float())

    model.train()
    if not errs or n_batch == 0:
        nan = dict(mean_median=float('nan'), acc30=float('nan'), acc15=float('nan'),
                   acc7_5=float('nan'), n=0)
        return dict(all=nan, easy=nan, loss=float('nan'))

    errs = torch.cat(errs).numpy()
    cls_ids = torch.cat(cls_ids).numpy()
    hard = torch.cat(hard_flags).numpy()

    all_stats, per_class_all = mean_median_and_acc(errs, cls_ids, n_classes, return_per_class=True)
    easy_stats, per_class_easy = mean_median_and_acc(errs[hard < 0.5], cls_ids[hard < 0.5], n_classes, return_per_class=True)
    out = dict(all=all_stats, easy=easy_stats, loss=loss_sum / n_batch, per_class=per_class_easy)

    if verbose:
        print("all")
        for c, st in sorted(per_class_all.items()):  # utilize the per_class_easy, yet not per_class_all
            print('    class {:2d}: n={:5d} median={:.4f} acc30={:.4f}'.format(
                c, st['n'], st['median'], st['acc30']))   
        print("easy")
        for c, st in sorted(per_class_easy.items()):  # utilize the per_class_easy, yet not per_class_all
            print('    class {:2d}: n={:5d} median={:.4f} acc30={:.4f}'.format(
                c, st['n'], st['median'], st['acc30']))
    return out
