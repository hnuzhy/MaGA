#!/usr/bin/env python
"""predict.py -- static-image HPE visualisation with a rendered 3D face mesh.

One row per sample:  Input | GT | <model 1> | <model 2> ...

Sources: DAD-3DHeads npz (--dad_split), AFLW2000 (--aflw_dir), PASCAL3D+
(--pascal_dir) or arbitrary images (--image / --folder, with --bbox,
--bbox_file or --detect).  Faces (DAD / AFLW2000) are rendered with SemiUHPE's
original Sim3DR mesh (renderer.py, vis_plot.py, compiled extension under
src/Sim3DR); objects (PASCAL3D+, category-agnostic) get RGB arrow axes drawn
from their rotation matrix instead.

Examples
--------
# one DAD sample
python predict.py --dad_split datasets/DAD3DHeads/DAD3D_test.npz --indices 0 \
    --models tools/models_dad.json --full_range --out_dir viz/dad

# hardest samples in an error band, stacked into one sheet
python predict.py --dad_split .../DAD3D_test.npz --select hardest --topk 3 \
    --err_min 20 --err_max 80 --stack --models tools/models_dad.json --out_dir viz/hard

# AFLW2000 (300W-LP models): dataset landmark crop + labels from the .mat files
python predict.py --aflw_dir datasets/AFLW2000 --indices 0,12,33 \
    --models tools/models_aflw.json --out_dir viz/aflw

# PASCAL3D+ hardest test samples (RGB axis arrows instead of the face mesh)
python predict.py --pascal_dir datasets/PASCAL3D --select hardest --topk 12 \
    --err_min 20 --stack --models tools/models_pascal.json --out_dir viz/pascal
# protocol B (test = PASCAL-val): add --ipdf_adj and tools/models_pascal_ipdf.json

# ordinary images
python predict.py --folder imgs --detect --snapshot ckpt.pth --network dinov3b
"""

import argparse
import csv
import json
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.model_v1 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO
from src.model_v3 import SixDRepNetDINOPlus, SixDRepNetResNet, SixDRepNetResNetPlus
from src.fisher.fisher_utils import batch_torch_A_to_R
from src import utils

NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
TO_TENSOR = transforms.Compose([transforms.ToTensor(), NORM])

PANEL = 300
HEAD = 30
FOOT = 48
GAP = 6
COL_OK, COL_WARN, COL_BAD = (60, 170, 60), (30, 160, 240), (50, 50, 220)


def parse_args():
    p = argparse.ArgumentParser(description="Static-image HPE visualisation with a 3D face mesh")
    # models
    p.add_argument("--models", default="", help="json list of models")
    p.add_argument("--snapshot", default="")
    p.add_argument("--network", default="repvgg")
    p.add_argument("--loss_type", default="Geodesic")
    p.add_argument("--emb_dim", type=int, default=0)
    p.add_argument("--n_classes", type=int, default=13)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--name", default="", help="display name in single-model mode")

    # input
    p.add_argument("--image", default="")
    p.add_argument("--folder", default="")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--dad_split", default="")
    p.add_argument("--aflw_dir", default="",
                   help="AFLW2000 image folder (e.g. datasets/AFLW2000); enables the "
                        "AFLW2000 source, using the dataset's own landmark crop and GT")
    p.add_argument("--aflw_list", default=os.path.join(ROOT, "datasets", "AFLW2000", "filesV2.txt"),
                   help="file list of stems (V2 = 1,964 images, as used by the reported runs)")
    p.add_argument("--pascal_dir", default="",
                   help="PASCAL3D+ data root (e.g. datasets/PASCAL3D); uses the test split of "
                        "src/datasets_pascal.Pascal3DPlus")
    p.add_argument("--pascal_json", default="",
                   help="override the json_annotation folder of PASCAL3D+")
    p.add_argument("--ipdf_adj", action="store_true",
                   help="PASCAL3D+ split protocol: test = PASCAL-val instead of ImageNet-val")
    p.add_argument("--pascal_class", default="",
                   help="only keep these PASCAL3D+ classes (names or 1..12, comma separated)")
    p.add_argument("--indices", default="")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--select", choices=["first", "all", "hardest"], default="first")
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--err_min", type=float, default=0.0)
    p.add_argument("--err_max", type=float, default=1e9)
    p.add_argument("--scan_csv", default="")
    p.add_argument("--ref_model", default="")

    # bbox
    p.add_argument("--bbox", default="")
    p.add_argument("--bbox_file", default="")
    p.add_argument("--detect", action="store_true")
    p.add_argument("--det_thresh", type=float, default=0.95)
    p.add_argument("--margin", type=float, default=None)
    p.add_argument("--crop_mode", choices=["auto", "dad", "max", "exact"], default="auto",
                   help="auto = dataset-appropriate (quoted bbox for DAD, landmark box for "
                        "AFLW2000); 'exact' = use the given box as-is and resize")

    # rendering
    p.add_argument("--face_dir", default=os.path.join(ROOT, "src", "face_assets"),
                   help="folder with vertices_trans.npy + triangles.npy")
    p.add_argument("--mesh_box", choices=["auto", "bbox", "detect"], default="bbox",
                   help="box the face mesh is anchored to: 'bbox' = the annotation box, "
                        "'detect' = a tight RetinaFace box, 'auto' = detect when found")
    p.add_argument("--draw_box", action="store_true", default=True,
                   help="draw the annotation bbox on the Input panel (default on)")
    p.add_argument("--no_draw_box", dest="draw_box", action="store_false")
    p.add_argument("--mesh_alpha", type=float, default=0.9, help="0..1 opacity of the rendered face")
    p.add_argument("--view_pad", type=float, default=0.45,
                   help="padding of the square panel around the bbox")

    # output
    p.add_argument("--out_dir", default="viz/predict")
    p.add_argument("--no_gt", action="store_true")
    p.add_argument("--no_input", action="store_true",
                   help="hide the Input panel in the row (the original image is still saved "
                        "as <name>_Input.png)")
    p.add_argument("--stack", action="store_true")
    p.add_argument("--no_split", action="store_true",
                   help="do not write the full-resolution per-panel images "
                        "(default: <name>_Input.png, <name>_GT.png, <name>_<model>.png)")
    p.add_argument("--csv_out", default="")
    p.add_argument("--gpu", dest="gpu_id", type=int, default=0)
    p.add_argument("--full_range", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Sim3DR renderer (SemiUHPE's original code, shipped in src/Sim3DR)
# --------------------------------------------------------------------------- #
_SIM3DR_DIR = os.environ.get("MAGA_SIM3DR_DIR", os.path.join(ROOT, "src", "Sim3DR"))
if _SIM3DR_DIR not in sys.path:
    sys.path.insert(0, _SIM3DR_DIR)
try:
    import semiuhpe_vis as _SV
    from semiuhpe_vis import convert_euler_bbox_to_6dof, convert_rotmat_bbox_to_6dof
    HAVE_SIM3DR = True
except Exception as _sim3dr_exc:
    HAVE_SIM3DR = False
    _SIM3DR_ERROR = str(_sim3dr_exc)


class Sim3DRRenderer:
    """SemiUHPE's Renderer behind a small interface.

    pose_kind = "rotmat" (DAD3DHeads) uses convert_rotmat_bbox_to_6dof(Rx180 @ R.T),
    pose_kind = "euler" (300W-LP / AFLW2000) uses convert_euler_bbox_to_6dof([p, y, r]).
    """

    def __init__(self, face_dir, pose_kind):
        self.app = _SV.Renderer(
            vertices_path=os.path.join(face_dir, "vertices_trans.npy"),
            triangles_path=os.path.join(face_dir, "triangles.npy"),
        )
        self.pose_kind = pose_kind

    def render(self, img_bgr, bbox, alpha, euler=None, rotation=None):
        h, w = img_bgr.shape[:2]
        K = np.array([[w + h, 0, w // 2], [0, w + h, h // 2], [0, 0, 1]], np.float64)
        if self.pose_kind == "euler":
            ang = [euler["pitch"], euler["yaw"], euler["roll"]]
            pose = convert_euler_bbox_to_6dof(ang, bbox, K)
        else:
            rot_mat = np.diag([1.0, -1.0, -1.0]) @ np.asarray(rotation, np.float64).T
            pose = convert_rotmat_bbox_to_6dof(rot_mat, bbox, K)
        tv = self.app.transform_vertices(img_bgr, [pose])
        return self.app.render(img_bgr, tv, alpha=alpha)


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
def _read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def build_model(spec, gpu):
    net, loss = spec["network"], spec.get("loss_type", "Geodesic")
    emb, ncls = int(spec.get("emb_dim", 0) or 0), int(spec.get("n_classes", 13) or 13)
    if net == "repvgg":
        return SixDRepNet(backbone_name="RepVGG-B1g2", backbone_file="", deploy=True,
                          pretrained=False, gpu_id=gpu, loss_type=loss)
    if net == "effnetv2s":
        return SixDRepNetEffNetV2(pretrained=False, gpu_id=gpu, model_name="S", loss_type=loss)
    if net == "effnetv2m":
        return SixDRepNetEffNetV2(pretrained=False, gpu_id=gpu, model_name="M", loss_type=loss)
    if net == "tinyvit":
        return SixDRepNetTinyViT(pretrained=False, gpu_id=gpu, loss_type=loss)
    if net == "dinov3s":
        if emb > 0:
            return SixDRepNetDINOPlus(model_name="vits16", pretrained=False, gpu_id=gpu,
                                      loss_type=loss, n_classes=ncls, emb_dim=emb)
        return SixDRepNetDINO(model_name="vits16", pretrained=False, gpu_id=gpu, loss_type=loss)
    if net == "dinov3b":
        if emb > 0:
            return SixDRepNetDINOPlus(model_name="vitb16", pretrained=False, gpu_id=gpu,
                                      loss_type=loss, n_classes=ncls, emb_dim=emb)
        return SixDRepNetDINO(model_name="vitb16", pretrained=False, gpu_id=gpu, loss_type=loss)
    if net == "resnet50":
        if emb > 0:
            return SixDRepNetResNetPlus(pretrained=False, gpu_id=gpu, model_name="R50",
                                        loss_type=loss, n_classes=ncls, emb_dim=emb)
        return SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R50", loss_type=loss)
    if net == "resnet101":
        if emb > 0:
            return SixDRepNetResNetPlus(pretrained=False, gpu_id=gpu, model_name="R101",
                                        loss_type=loss, n_classes=ncls, emb_dim=emb)
        return SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R101", loss_type=loss)
    raise NameError(f"unknown network: {net}")


def load_spec(spec, gpu):
    model = build_model(spec, gpu)
    sd = torch.load(spec["snapshot"], map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"  [{spec['name']}] note: {len(missing)} missing / {len(unexpected)} unexpected keys")
    model.cuda(gpu).eval()
    return model


def collect_specs(args):
    if args.models:
        specs = _read_json(args.models)
        for s in specs:
            s.setdefault("name", os.path.basename(s["snapshot"]))
            s.setdefault("loss_type", args.loss_type)
            if args.tta:
                s.setdefault("tta", True)
            if not os.path.isfile(s["snapshot"]):
                sys.exit(f"snapshot not found: {s['snapshot']}")
        return specs
    if not args.snapshot:
        sys.exit("give either --models model.json or --snapshot ckpt.pth")
    if not os.path.isfile(args.snapshot):
        sys.exit(f"snapshot not found: {args.snapshot}")
    return [{"name": args.name or os.path.basename(os.path.dirname(args.snapshot)) or "model",
             "network": args.network, "loss_type": args.loss_type,
             "snapshot": args.snapshot, "emb_dim": args.emb_dim,
             "n_classes": args.n_classes, "tta": args.tta}]


def average_rotations(R1, R2):
    M = (R1 + R2).float()
    U, _, Vh = torch.linalg.svd(M)
    D = torch.eye(3, device=M.device, dtype=M.dtype).expand_as(M).clone()
    D[:, 2, 2] = torch.det(U @ Vh).sign()
    return U @ D @ Vh


@torch.no_grad()
def predict_batch(model, spec, tensors, gpu, class_ids=None):
    x = tensors.cuda(gpu)
    emb = int(spec.get("emb_dim", 0) or 0)
    kw = {}
    if emb > 0:
        if class_ids is not None:
            kw["class_idx"] = torch.as_tensor(class_ids, dtype=torch.long, device=x.device)
        elif spec.get("class_idx") is not None:
            kw["class_idx"] = torch.full((x.shape[0],), int(spec["class_idx"]),
                                         dtype=torch.long, device=x.device)
    out = model(x, **kw) if kw else model(x)
    if spec.get("loss_type", "Geodesic") == "Fisher":
        out = batch_torch_A_to_R(out.view(-1, 3, 3))
    if spec.get("tta", False):
        out2 = model(torch.flip(x, dims=[3]), **kw) if kw else model(torch.flip(x, dims=[3]))
        if spec.get("loss_type", "Geodesic") == "Fisher":
            out2 = batch_torch_A_to_R(out2.view(-1, 3, 3))
        S = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=out.device, dtype=out.dtype))
        out = average_rotations(out, S @ out2 @ S)
    return out.float().cpu()


# --------------------------------------------------------------------------- #
# geometry / io helpers
# --------------------------------------------------------------------------- #
def clamp_box(bbox, w, h):
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return 0, 0, w, h
    return x1, y1, x2, y2


def crop_for_model(img_pil, bbox, mode="dad", margin=0.15, size=224):
    if mode == "exact":
        # the box already IS the final crop (AFLW2000 landmark box); resize with
        # PIL's default filter, exactly like the dataset does
        return img_pil.crop(tuple(int(round(v)) for v in bbox)).resize((size, size))
    W, H = img_pil.size
    x1, y1, x2, y2 = bbox
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    cx, cy = x1 + w / 2.0, y1 + h / 2.0
    side = (w + h) / 2.0 if mode == "dad" else max(w, h)
    half = (0.5 + margin) * side
    nx1, ny1 = max(int(cx - half), 0), max(int(cy - half), 0)
    nx2, ny2 = min(int(cx + half), W - 1), min(int(cy + half), H - 1)
    crop = img_pil.crop((nx1, ny1, nx2, ny2))
    cw, ch = crop.size
    s = max(cw, ch)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(crop, ((s - cw) // 2, (s - ch) // 2))
    return canvas.resize((size, size), Image.BILINEAR)


def display_crop(img_bgr, bbox, pad=0.45):
    """Square view around the bbox (``pad`` of the bbox's longest side)."""
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(w, h) * (1 + 2 * pad)
    ax1, ay1 = int(cx - side / 2), int(cy - side / 2)
    ax2, ay2 = int(cx + side / 2), int(cy + side / 2)
    canvas = np.zeros((max(ay2 - ay1, 1), max(ax2 - ax1, 1), 3), np.uint8)
    sx1, sy1 = max(ax1, 0), max(ay1, 0)
    sx2, sy2 = min(ax2, W), min(ay2, H)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1 - ay1:sy2 - ay1, sx1 - ax1:sx2 - ax1] = img_bgr[sy1:sy2, sx1:sx2]
    return canvas, (ax1, ay1)


def geodesic_deg(R1, R2):
    cos = (np.trace(R1 @ R2.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def euler_deg(R, gpu, full_range):
    t = torch.from_numpy(np.asarray(R, np.float32)).unsqueeze(0).cuda(gpu)
    e = utils.compute_euler_angles_from_rotation_matrices(t, full_range=full_range) * 180.0 / np.pi
    e = e[0].detach().cpu().numpy()
    return dict(pitch=float(e[0]), yaw=float(e[1]), roll=float(e[2]))


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def put(img, text, org, scale=0.42, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _euler_line(e):
    return f"y{e['yaw']:+6.1f} p{e['pitch']:+6.1f} r{e['roll']:+6.1f}"


def _safe_name(name):
    """Make a display name safe for a file name (keep +, (), letters, dots)."""
    return re.sub(r'[<>:"/\\|?*\s]+', "_", str(name)).strip("_") or "panel"


def draw_axes(img_bgr, bbox, R):
    """Draw the object axes of a world->camera rotation R from the bbox centre.

    X red, Y green, Z blue; the camera axes are x right / y down, so a world
    direction v projects to (v[0], v[1]) times the arrow length.
    """
    vis = img_bgr.copy()
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    length = 0.45 * max(x2 - x1, y2 - y1)
    origin = (int(round(cx)), int(round(cy)))
    for k, color in ((0, (0, 0, 255)), (1, (0, 255, 0)), (2, (255, 0, 0))):
        d = np.asarray(R, np.float64)[:, k]
        tip = (int(round(cx + length * d[0])), int(round(cy + length * d[1])))
        # cv2.arrowedLine(vis, origin, tip, color, 2, cv2.LINE_AA, tipLength=0.2)
        cv2.arrowedLine(vis, origin, tip, color, 4, cv2.LINE_AA, tipLength=0.15)
    return vis


def render_sample(img_path, bbox, gt_R, gt_euler, preds, out_path, args, renderer, gpu,
                  class_name=None):
    img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        print(f"  [skip] cannot read {img_path}")
        return None
    disp, origin = display_crop(img_bgr, bbox, args.view_pad)
    H, W = disp.shape[:2]
    ax1, ay1 = origin

    def tile(full_bgr):
        """Cut the same display window out of a full-size image and resize."""
        Hf, Wf = full_bgr.shape[:2]
        x0, y0 = max(ax1, 0), max(ay1, 0)
        x1c, y1c = min(ax1 + W, Wf), min(ay1 + H, Hf)
        sub = np.zeros((H, W, 3), np.uint8)
        if x1c > x0 and y1c > y0:
            sub[y0 - ay1:y1c - ay1, x0 - ax1:x1c - ax1] = full_bgr[y0:y1c, x0:x1c]
        return cv2.resize(sub, (PANEL, PANEL), interpolation=cv2.INTER_AREA)

    def strip(title, subtitle, color):
        s = np.zeros((FOOT, PANEL, 3), np.uint8)
        put(s, title, (6, 16), 0.44, (235, 235, 235))
        put(s, subtitle, (6, 38), 0.40, color)
        return s

    # the mesh may be anchored to a tighter face box than the annotation bbox;
    # the model always sees the annotation crop, so errors stay comparable
    mesh_bbox = bbox
    if renderer is not None and args.mesh_box in ("auto", "detect"):
        det = detect_bbox(img_bgr, gpu, args.det_thresh)
        if det is not None:
            mesh_bbox = clamp_box(det, img_bgr.shape[1], img_bgr.shape[0])
        elif args.mesh_box == "detect":
            print("  [warn] no face detected for the mesh, falling back to the annotation box")

    panels = []
    # full-resolution images written as one file per panel (no captions, no resize);
    # the original image is always exported, even when the Input panel is hidden
    split_images = [("Input", img_bgr)]
    if not args.no_input:
        tile_in = tile(img_bgr)
        if args.draw_box:
            sx, sy = PANEL / W, PANEL / H
            p1 = (int((bbox[0] - ax1) * sx), int((bbox[1] - ay1) * sy))
            p2 = (int((bbox[2] - ax1) * sx), int((bbox[3] - ay1) * sy))
            cv2.rectangle(tile_in, p1, p2, (0, 220, 0), 1)
            if mesh_bbox is not bbox:
                m1 = (int((mesh_bbox[0] - ax1) * sx), int((mesh_bbox[1] - ay1) * sy))
                m2 = (int((mesh_bbox[2] - ax1) * sx), int((mesh_bbox[3] - ay1) * sy))
                cv2.rectangle(tile_in, m1, m2, (0, 170, 255), 1)
        panels.append(np.vstack([tile_in,
                                 strip("Input", os.path.basename(img_path)[:34], (200, 200, 200))]))

    def face_render(R, euler, alpha):
        if renderer is None:                      # objects (PASCAL3D+): RGB axes
            return draw_axes(img_bgr, mesh_bbox, R)
        return renderer.render(img_bgr, mesh_bbox, alpha, euler=euler, rotation=R)

    if gt_R is not None and not args.no_gt:
        vis_gt = face_render(gt_R, gt_euler, args.mesh_alpha)
        panels.append(np.vstack([tile(vis_gt),
                                 strip("GT", _euler_line(gt_euler), (240, 240, 240))]))
        split_images.append(("GT", vis_gt))

    for name, R, e in preds:
        if gt_R is None:
            sub, col = _euler_line(e), (200, 200, 200)
        else:
            err = geodesic_deg(R, gt_R)
            col = COL_OK if err < 10 else (COL_WARN if err < 30 else COL_BAD)
            sub = f"{_euler_line(e)}   err {err:5.2f}"
        vis_m = face_render(R, e, args.mesh_alpha)
        panels.append(np.vstack([tile(vis_m), strip(name, sub, col)]))
        split_images.append((name, vis_m))

    total_w = len(panels) * PANEL + (len(panels) - 1) * GAP
    head = np.full((HEAD, total_w, 3), 28, np.uint8)
    title = os.path.basename(img_path)
    if class_name:
        title = f"{title}  [{class_name}]"
    put(head, title[:110], (6, 20), 0.5, (255, 255, 255))
    if gt_euler is not None:
        put(head, "GT  " + _euler_line(gt_euler), (total_w - 250, 20), 0.45, (200, 220, 255))

    body = np.full((PANEL + FOOT, total_w, 3), 40, np.uint8)
    x = 0
    for p in panels:
        body[:, x:x + PANEL] = p
        x += PANEL + GAP
    fig = np.vstack([head, body])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, fig)

    # one extra original-size file per method, ready for re-layout in the paper
    if not args.no_split:
        out_dir = os.path.dirname(out_path) or "."
        base = os.path.splitext(os.path.basename(out_path))[0]
        for name, img_full in split_images:
            cv2.imwrite(os.path.join(out_dir, f"{base}_{_safe_name(name)}.png"), img_full)
    return fig


# --------------------------------------------------------------------------- #
# sample sources
# --------------------------------------------------------------------------- #
def list_folder(folder, recursive):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if recursive:
        out = [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs
               if f.lower().endswith(exts)]
    else:
        out = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)]
    return sorted(out)


def load_dad(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    # DAD-3DHeads stores [x, y, w, h]; the drawing code expects [x1, y1, x2, y2]
    wh = np.asarray(d["bbox"], np.float64)
    boxes = np.stack([wh[:, 0], wh[:, 1], wh[:, 0] + wh[:, 2], wh[:, 1] + wh[:, 3]], axis=1)
    return ([str(p) for p in d["image"].tolist()],
            np.asarray(d["pose"], np.float64), boxes)


def load_aflw_list(list_path):
    """One image stem per line (comments/blank lines ignored)."""
    out = []
    with open(list_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(os.path.splitext(s)[0] if s.lower().endswith((".jpg", ".png")) else s)
    return out


def aflw_gt(mat_path):
    """(pitch, yaw, roll) in degrees exactly as the dataset labels them.

    Mirrors AFLW2000.__getitem__: read Pose_Para[:3], fold by +-360, clip to
    +-89.99 degrees, rebuild the rotation with get_R.
    """
    pitch, yaw, roll = (float(v) for v in utils.get_ypr_from_mat(mat_path))
    pitch, yaw, roll = np.degrees([pitch, yaw, roll])
    for v in (pitch, yaw, roll):
        while abs(v) > 180:
            v -= np.sign(v) * 360
    pitch = float(np.clip(pitch, -89.99, 89.99))
    yaw = float(np.clip(yaw, -89.99, 89.99))
    roll = float(np.clip(roll, -89.99, 89.99))
    R = utils.get_R(np.radians(pitch), np.radians(yaw), np.radians(roll))
    return {"pitch": pitch, "yaw": yaw, "roll": roll}, R


def aflw_box(mat_path, img_w, img_h):
    """Landmark box with the dataset's own recipe.

    The returned box is the final square in image coordinates; it may stick out
    of the image (PIL's crop fills out-of-bounds with black, as the dataset does).
    """
    pt2d = utils.get_pt2d_from_mat(mat_path)
    xs, ys = np.asarray(pt2d[0, :], np.float64), np.asarray(pt2d[1, :], np.float64)
    keep_x, keep_y = xs > 0.0, ys > 0.0
    sel = keep_x if keep_x.sum() <= keep_y.sum() else keep_y   # "fewer positives"
    if not sel.any():
        sel = np.ones_like(xs, dtype=bool)
    xs, ys = xs[sel], ys[sel]
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    side = max(x2 - x1, y2 - y1)
    ad = 0.2
    nx1 = max(int(x1 - ad * side), 0)
    nx2 = min(int(x2 + ad * side), img_w - 1)
    ny1 = max(int(y1 - ad * side * 2), 0)          # 2x margin above the forehead
    ny2 = min(int(y2 + ad * side), img_h - 1)
    tw, th = nx2 - nx1, ny2 - ny1
    if th > tw:
        p = (th - tw) // 2
        nx1, nx2 = nx1 - p, nx2 + p
    else:
        p = (tw - th) // 2
        ny1, ny2 = ny1 - p, ny2 + p
    return [nx1, ny1, nx2, ny2]


def bbox_from_file(path, img_path):
    table = _read_json(path)
    for key in (img_path, os.path.basename(img_path), os.path.abspath(img_path),
                os.path.basename(img_path).split(".")[0]):
        if key in table:
            return table[key]
    return None


_DETECTOR = None


def detect_bbox(img_bgr, gpu, thresh):
    global _DETECTOR
    if _DETECTOR is None:
        from face_detection import RetinaFace
        _DETECTOR = RetinaFace(gpu_id=gpu)
    best = None
    for box, _, score in _DETECTOR(img_bgr):
        if score >= thresh and (best is None or score > best[0]):
            best = (score, box)
    return None if best is None else [float(v) for v in best[1]]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    gpu = args.gpu_id
    torch.backends.cudnn.enabled = True

    specs = collect_specs(args)
    print(f"models: {[s['name'] for s in specs]}")
    models = [(s, load_spec(s, gpu)) for s in specs]

    if args.pascal_dir:
        renderer = None
        print("objects: RGB axis arrows (PASCAL3D+)")
    else:
        if not HAVE_SIM3DR:
            sys.exit(f"Sim3DR import failed ({_SIM3DR_ERROR}); "
                     f"build it with src/Sim3DR/build_sim3dr.bat")
        pose_kind = "rotmat" if args.dad_split else "euler"
        print(f"face mesh: {args.face_dir} (renderer=sim3dr, pose={pose_kind})")
        renderer = Sim3DRRenderer(args.face_dir, pose_kind)

    if args.crop_mode and args.crop_mode != "auto":
        crop_mode = args.crop_mode
    else:
        crop_mode = ("exact" if args.aflw_dir else
                     ("dad" if (args.dad_split or args.pascal_dir) else "max"))
    margin = args.margin if args.margin is not None else (0.15 if crop_mode == "dad" else 0.2)

    samples = []
    if args.dad_split:
        images, poses, boxes = load_dad(args.dad_split)
        if args.indices:
            idx = []
            for tok in [t.strip() for t in args.indices.split(",") if t.strip()]:
                if tok.lstrip("-").isdigit():
                    idx.append(int(tok))
                else:
                    hits = [i for i, p in enumerate(images) if tok.lower() in os.path.basename(p).lower()]
                    if not hits:
                        sys.exit(f"--indices: no DAD sample matches '{tok}'")
                    idx.append(hits[0])
            idx = [i for i in idx if 0 <= i < len(images)]
        else:
            idx = list(range(0, len(images), args.stride))
            if args.select == "first":
                idx = idx[: args.topk]
        for i in idx:
            R = utils.get_R(np.radians(poses[i][1]), np.radians(poses[i][0]), np.radians(poses[i][2]))
            samples.append((images[i], boxes[i].tolist(),
                            euler_deg(R, gpu, args.full_range), R, f"dad{i:05d}", None))
    elif args.aflw_dir:
        stems = load_aflw_list(args.aflw_list)
        if not stems:
            sys.exit(f"--aflw_list: no entries in {args.aflw_list}")
        if args.indices:
            idx = []
            for tok in [t.strip() for t in args.indices.split(",") if t.strip()]:
                if tok.lstrip("-").isdigit():
                    idx.append(int(tok))
                else:
                    hits = [i for i, s in enumerate(stems) if tok.lower() in s.lower()]
                    if not hits:
                        sys.exit(f"--indices: no AFLW2000 sample matches '{tok}'")
                    idx.append(hits[0])
        elif args.select == "first":
            idx = list(range(0, len(stems), args.stride))[: args.topk]
        else:
            idx = list(range(0, len(stems), args.stride))
        for i in idx:
            if not 0 <= i < len(stems):
                continue
            stem = stems[i]
            img_path = os.path.join(args.aflw_dir, stem + ".jpg")
            mat_path = os.path.join(args.aflw_dir, stem + ".mat")
            if not os.path.isfile(img_path):
                print(f"  [skip] missing image {img_path}")
                continue
            if not os.path.isfile(mat_path):
                print(f"  [skip] missing annotation {mat_path}")
                continue
            pil = Image.open(img_path)
            w, h = pil.size
            pil.close()
            try:
                box = aflw_box(mat_path, w, h)
                gt_e, gt_R = aflw_gt(mat_path)
            except Exception as exc:                     # corrupt .mat / landmarks
                print(f"  [skip] {stem}: {exc}")
                continue
            samples.append((img_path, box, gt_e, gt_R, f"aflw{i:05d}", None))
    elif args.pascal_dir:
        from src.datasets_pascal import PASCAL_CLASSES, Pascal3DPlus
        ds = Pascal3DPlus(args.pascal_dir,
                          transform=None, train_mode=False,
                          ipdf_adj=args.ipdf_adj,
                          json_dir=(args.pascal_json or None))
        ids = list(ds.indices)

        keep_cls = set()
        for tok in [t.strip().lower() for t in args.pascal_class.split(",") if t.strip()]:
            if tok.lstrip("-").isdigit():
                keep_cls.add(int(tok))
            elif tok in PASCAL_CLASSES:
                keep_cls.add(PASCAL_CLASSES.index(tok) + 1)
            else:
                sys.exit(f"--pascal_class: unknown class '{tok}'")
        if keep_cls:
            ids = [i for i in ids if int(ds.samples[i]["class"]) in keep_cls]

        if args.indices:
            sel = []
            for tok in [t.strip() for t in args.indices.split(",") if t.strip()]:
                if tok.lstrip("-").isdigit():
                    sel.append(int(tok))
                else:
                    hits = [k for k, i in enumerate(ids)
                            if tok.lower() in os.path.basename(ds.samples[i]["filename"]).lower()]
                    if not hits:
                        sys.exit(f"--indices: no PASCAL3D+ sample matches '{tok}'")
                    sel.append(hits[0])
            ids = [ids[k] for k in sel if 0 <= k < len(ids)]
        else:
            ids = ids[:: args.stride]
            if args.select == "first":
                ids = ids[: args.topk]

        for i in ids:
            s = ds.samples[i]
            cls = int(s["class"])
            img_path = os.path.join(ds.image_root, s["filename"])
            if not os.path.isfile(img_path):
                print(f"  [skip] missing image {img_path}")
                continue
            R = np.asarray(s["R"], np.float64).reshape(3, 3)
            samples.append((img_path, [float(v) for v in s["bbox"]],
                            euler_deg(R, gpu, args.full_range), R,
                            f"pascal{i:05d}", cls))
    elif args.image:
        bbox = [float(v) for v in args.bbox.split(",")] if args.bbox else None
        if bbox is None and args.bbox_file:
            bbox = bbox_from_file(args.bbox_file, args.image)
        samples.append((args.image, bbox, None, None,
                        os.path.splitext(os.path.basename(args.image))[0], None))
    elif args.folder:
        files = list_folder(args.folder, args.recursive)[:: args.stride]
        if not args.indices and args.select == "first":
            files = files[: args.topk]
        for f in files:
            bbox = [float(v) for v in args.bbox.split(",")] if args.bbox else None
            if bbox is None and args.bbox_file:
                bbox = bbox_from_file(args.bbox_file, f)
            samples.append((f, bbox, None, None,
                            os.path.splitext(os.path.basename(f))[0], None))
    else:
        sys.exit("give --image, --folder, --dad_split, --aflw_dir or --pascal_dir")

    print(f"samples: {len(samples)} | crop_mode={crop_mode} margin={margin}")

    if args.select == "hardest":
        if not (args.dad_split or args.aflw_dir or args.pascal_dir):
            sys.exit("--select hardest needs --dad_split, --aflw_dir or --pascal_dir")
        ref = args.ref_model or specs[0]["name"]
        spec, model = next((s, m) for s, m in models if s["name"] == ref)
        print(f"scanning {len(samples)} samples with '{ref}' ...")
        scored, scan_bs = [], 16
        for start in range(0, len(samples), scan_bs):
            chunk = list(enumerate(samples))[start:start + scan_bs]
            tensors, metas, class_ids = [], [], []
            for k, (path, bbox, gt_e, gt_R, tag, cls) in chunk:
                pil = Image.open(path).convert("RGB")
                # 'exact' boxes are already the final crop (they may extend past the
                # image edge; PIL fills that area with black, as the dataset does)
                b = (bbox if (bbox is not None and crop_mode == "exact")
                     else (clamp_box(bbox, *pil.size) if bbox is not None
                           else detect_bbox(cv2.imread(path, cv2.IMREAD_COLOR), gpu,
                                            args.det_thresh)))
                if b is None:
                    continue
                tensors.append(TO_TENSOR(crop_for_model(pil, b, crop_mode, margin)))
                metas.append((k, gt_R))
                class_ids.append(cls)
            if not tensors:
                continue
            Rs = predict_batch(model, spec, torch.stack(tensors), gpu,
                               class_ids=None if class_ids[0] is None else class_ids)
            for (k, gt_R), R in zip(metas, Rs):
                scored.append((geodesic_deg(R.numpy(), gt_R), k))
            if start % 320 == 0:
                print(f"  {min(start + scan_bs, len(samples))}/{len(samples)}")
        scored.sort(key=lambda t: (-t[0], t[1]))

        if args.scan_csv:
            os.makedirs(os.path.dirname(args.scan_csv) or ".", exist_ok=True)
            with open(args.scan_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["sample_index", "tag", "image", "ref_error_deg"])
                for err, k in sorted(scored, key=lambda t: t[1]):
                    p_, _, _, _, tg, _ = samples[k]
                    w.writerow([k, tg, os.path.basename(p_), f"{err:.4f}"])
            print(f"saved {args.scan_csv}")

        band = [(e, k) for e, k in scored if args.err_min <= e <= args.err_max]
        if not band:
            print(f"  [warn] empty band [{args.err_min}, {args.err_max}]; using the hardest overall")
            band = scored
        keep = {k for _, k in band[: args.topk]}
        samples = [s for i, s in enumerate(samples) if i in keep]
        if band:
            print(f"kept {len(samples)} samples in [{args.err_min:g}, {args.err_max:g}] deg "
                  f"({band[0][0]:.1f} .. {band[min(len(samples), len(band)) - 1][0]:.1f} deg)")

    rows, sheets = [], []
    class_names = None
    for n, (path, bbox, gt_e, gt_R, tag, cls) in enumerate(samples, 1):
        pil = Image.open(path).convert("RGB")
        if bbox is None:
            if not args.detect:
                print(f"  [skip] {os.path.basename(path)}: no bbox (--bbox/--bbox_file/--detect)")
                continue
            bbox = detect_bbox(cv2.imread(path, cv2.IMREAD_COLOR), gpu, args.det_thresh)
            if bbox is None:
                print(f"  [skip] {os.path.basename(path)}: no face detected")
                continue
        if crop_mode != "exact":
            bbox = clamp_box(bbox, *pil.size)
        tensor = TO_TENSOR(crop_for_model(pil, bbox, crop_mode, margin)).unsqueeze(0)

        class_name = None
        if cls is not None:
            if class_names is None:
                from src.datasets_pascal import PASCAL_CLASSES
                class_names = PASCAL_CLASSES
            class_name = class_names[int(cls) - 1]

        preds = []
        for spec, model in models:
            R = predict_batch(model, spec, tensor, gpu,
                              class_ids=None if cls is None else [cls])[0].numpy()
            e = euler_deg(R, gpu, args.full_range)
            preds.append((spec["name"], R, e))
            if gt_R is not None:
                rows.append(dict(sample=tag, image=os.path.basename(path), model=spec["name"],
                                 yaw=e["yaw"], pitch=e["pitch"], roll=e["roll"],
                                 err_deg=geodesic_deg(R, gt_R),
                                 gt_yaw=gt_e["yaw"], gt_pitch=gt_e["pitch"], gt_roll=gt_e["roll"]))

        out_path = os.path.join(args.out_dir, f"{n:03d}_{tag}.png")
        fig = render_sample(path, bbox, gt_R, gt_e, preds, out_path, args, renderer, gpu,
                            class_name=class_name)
        if fig is not None:
            sheets.append(fig)
        errs = "  ".join(f"{nm}:{geodesic_deg(R, gt_R):5.2f}" for nm, R, _ in preds) \
            if gt_R is not None else ""
        print(f"  [{n}/{len(samples)}] {os.path.basename(path):42s} {errs}")

    if args.stack and sheets:
        wmin = min(s.shape[1] for s in sheets)
        pad = [np.pad(s, ((0, 0), (0, wmin - s.shape[1]), (0, 0)), constant_values=30)
               if s.shape[1] < wmin else s for s in sheets]
        out = []
        for s in pad:
            out += [s, np.full((GAP, wmin, 3), 90, np.uint8)]
        cv2.imwrite(os.path.join(args.out_dir, "_sheet.png"), np.vstack(out[:-1]))
        print(f"saved {os.path.join(args.out_dir, '_sheet.png')}")

    if args.csv_out and rows:
        os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
        with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"saved {args.csv_out} ({len(rows)} rows)")
    print(f"figures: {args.out_dir}")


if __name__ == "__main__":
    main()
