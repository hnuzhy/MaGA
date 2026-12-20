import os
import sys
import math
import torch
import numpy as np
from pytorch3d import transforms as trans
from src import utils
from backbone.repvgg import repvgg_model_convert
from src.fisher.fisher_utils import batch_torch_A_to_R
from src.model_v1 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO
# from src.model_v2 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO

class _Tee:
    """Write console output to stdout *and* to a log file at the same time.

    Installed as ``sys.stdout`` so every ``print`` in this script -- and in the
    modules it calls -- ends up in ``logs.txt`` without touching the individual
    print statements. The file is opened in append mode and line buffered, so
    the log stays complete even if training is interrupted with Ctrl+C.
    """

    def __init__(self, path, stream=None):
        self.stream = stream if stream is not None else sys.__stdout__
        self.file = open(path, 'a', encoding='utf-8', buffering=1)
        self.path = path

    def write(self, data):
        self.stream.write(data)
        self.file.write(data)
        return len(data)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        try:
            self.stream.flush()
        except Exception:
            pass
        try:
            self.file.flush()
        except Exception:
            pass

    def isatty(self):
        return getattr(self.stream, 'isatty', lambda: False)()

    def fileno(self):
        return self.stream.fileno()

    @property
    def encoding(self):
        return getattr(self.stream, 'encoding', 'utf-8')

    def close(self):
        self.flush()
        try:
            self.file.close()
        except Exception:
            pass


def _restore_stdout(tee):
    """Put the real stdout back and close the log (registered with atexit)."""
    try:
        sys.stdout = tee.stream
    except Exception:
        sys.stdout = sys.__stdout__
    tee.close()


def build_model_for_conversion(args, gpu=0):
    """Rebuild the architecture with ``deploy=False`` and no pretrained weights.

    This mirrors what tools/convert_v2.py does: the training-time state dict is
    loaded into a fresh (non-deploy) model, and ``repvgg_model_convert`` then
    fuses the RepVGG branches into ``rbr_reparam`` convolutions. For the other
    backbones there is nothing to reparameterise, so the conversion just writes
    a plain state dict -- which is exactly what convert_v2.py produces.
    """
    if args.network == "repvgg":
        return SixDRepNet(backbone_name='RepVGG-B1g2', backbone_file='',
                          deploy=False, pretrained=False, loss_type=args.loss_type)
    if args.network == "effnetv2s":
        return SixDRepNetEffNetV2(pretrained=False, gpu_id=gpu, model_name="S", loss_type=args.loss_type)
    if args.network == "effnetv2m":
        return SixDRepNetEffNetV2(pretrained=False, gpu_id=gpu, model_name="M", loss_type=args.loss_type)
    if args.network == "tinyvit":
        return SixDRepNetTinyViT(pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "dinov3s":
        if getattr(args, 'emb_dim', 0) > 0:
            from src.model_v3 import SixDRepNetDINOPlus
            return SixDRepNetDINOPlus(model_name="vits16", pretrained=False, gpu_id=gpu,
                                      loss_type=args.loss_type,
                                      n_classes=getattr(args, 'n_classes', 13),
                                      emb_dim=args.emb_dim)
        return SixDRepNetDINO(model_name="vits16", pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "dinov3b":
        if getattr(args, 'emb_dim', 0) > 0:
            from src.model_v3 import SixDRepNetDINOPlus
            return SixDRepNetDINOPlus(model_name="vitb16", pretrained=False, gpu_id=gpu,
                                      loss_type=args.loss_type,
                                      n_classes=getattr(args, 'n_classes', 13),
                                      emb_dim=args.emb_dim)
        return SixDRepNetDINO(model_name="vitb16", pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "resnet50":
        if getattr(args, 'emb_dim', 0) > 0:
            from src.model_v3 import SixDRepNetResNetPlus
            return SixDRepNetResNetPlus(pretrained=False, gpu_id=gpu, model_name="R50",
                                        loss_type=args.loss_type,
                                        n_classes=getattr(args, 'n_classes', 13),
                                        emb_dim=args.emb_dim)
        from src.model_v3 import SixDRepNetResNet
        return SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R50",
                                loss_type=args.loss_type)
    if args.network == "resnet101":
        if getattr(args, 'emb_dim', 0) > 0:
            from src.model_v3 import SixDRepNetResNetPlus
            return SixDRepNetResNetPlus(pretrained=False, gpu_id=gpu, model_name="R101",
                                        loss_type=args.loss_type,
                                        n_classes=getattr(args, 'n_classes', 13),
                                        emb_dim=args.emb_dim)
        from src.model_v3 import SixDRepNetResNet
        return SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R101",
                                loss_type=args.loss_type)
    raise NameError('Error: not a valid network name')

def load_filtered_state_dict(model, snapshot):
    # By user apaszke from discuss.pytorch.org
    model_dict = model.state_dict()
    snapshot = {k: v for k, v in snapshot.items() if k in model_dict}
    model_dict.update(snapshot)
    model.load_state_dict(model_dict)


def convert_best(best_path, run_dir, args, gpu=0):
    """Turn best.pth into a model that can be loaded directly (e.g. by test_v2.py).

    Equivalent to:  python tools/convert_v2.py best.pth best_deploy.pth \
                        --network <net> --loss_type <loss>
    """
    print('Converting {} ...'.format(best_path))
    deploy_model = build_model_for_conversion(args, gpu)
    # torch>=2.6 loads with weights_only=True by default, which rejects the
    # numpy scalars that older DAD3DHeads checkpoints stored as metadata
    # ('val_mae': np.float64). The file is written by our own train.py, so
    # falling back to weights_only=False is safe here.
    try:
        ckpt = torch.load(best_path, map_location='cpu')
    except Exception as exc:
        print('  ({}; reloading with weights_only=False)'.format(type(exc).__name__))
        ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
    state = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    load_filtered_state_dict(deploy_model, state)

    # converted_path = os.path.join(run_dir, 'best_deploy.pth')
    converted_path = os.path.join(run_dir, 'best.pth')  # rewrite the original best.pth
    repvgg_model_convert(deploy_model, save_path=converted_path)
    del deploy_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print('Converted model saved to {}'.format(converted_path))
    if 'val_mae' in ckpt:
        print('  (from iter {}, val MAE {:.4f})'.format(ckpt.get('iter', -1), ckpt['val_mae']))
    return converted_path


def _circular_error_sum(pred_deg, gt_deg, three_way=False):
    """Sum of circular |pred - gt| over a batch, matching test_v2.py.

    three_way=True is what test_v2.py uses for DAD3DHeads (only +-360 shifts);
    the other datasets also consider +-180.
    """
    cands = [torch.abs(pred_deg - gt_deg),
             torch.abs(pred_deg + 360 - gt_deg),
             torch.abs(pred_deg - 360 - gt_deg)]
    if not three_way:
        cands += [torch.abs(pred_deg + 180 - gt_deg),
                  torch.abs(pred_deg - 180 - gt_deg)]
    return torch.min(torch.stack(cands, 0), 0)[0].sum()


@torch.no_grad()
def evaluate(model, loader, crit, gpu, loss_type, is_dad, limit=0):
    """Single-view evaluation: mean loss + yaw/pitch/roll MAE (test_v2.py protocol).

    Validation always runs on one view per image, even when training uses K > 1,
    so the number is directly comparable with the test script and across K.
    """
    model.eval()
    total = 0
    yaw_err = pitch_err = roll_err = 0.0
    loss_sum, n_batch = 0.0, 0
    err_relative_deg_list = []

    for bi, (images, r_label, cont_labels, _) in enumerate(loader):
        if limit and bi >= limit:
            break
        images = images.cuda(gpu, non_blocking=True)
        r_label = r_label.cuda(gpu).float()

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(images)
        out = out.float()

        loss = crit(r_label, out)
        loss_sum += loss.item()
        n_batch += 1

        R_pred = batch_torch_A_to_R(out.view(-1, 3, 3)) if loss_type == 'Fisher' else out
        euler = utils.compute_euler_angles_from_rotation_matrices(R_pred, full_range=is_dad) * 180 / math.pi
        p_pred, y_pred, r_pred = euler[:, 0].cpu(), euler[:, 1].cpu(), euler[:, 2].cpu()

        gt_y, gt_p, gt_r = cont_labels[:, 0] * 180 / math.pi, cont_labels[:, 1] * 180 / math.pi, cont_labels[:, 2] * 180 / math.pi
        total += cont_labels.size(0)
        pitch_err += _circular_error_sum(gt_p, p_pred, is_dad).item()
        yaw_err += _circular_error_sum(gt_y, y_pred, is_dad).item()
        roll_err += _circular_error_sum(gt_r, r_pred, is_dad).item()

        if is_dad:
            err_rad = trans.so3_relative_angle(R_pred, r_label)
            err_deg = torch.rad2deg(err_rad).detach().cpu().numpy()  # (bs,)
            err_relative_deg_list.append(err_deg)

    model.train()
    if total == 0 or n_batch == 0:
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan')
    
    if is_dad:
        err_relative_deg_list = np.concatenate(err_relative_deg_list, 0)
        e_deg = np.mean(err_relative_deg_list)  # [Full-range HPE] Relative Angle mean (for DAD-3DHeads)
        return (float(loss_sum / n_batch),
            float(yaw_err / total), float(pitch_err / total), float(roll_err / total),
            float(e_deg))
    else:
        return (loss_sum / n_batch,
            yaw_err / total, pitch_err / total, roll_err / total,
            (yaw_err + pitch_err + roll_err) / (total * 3))

