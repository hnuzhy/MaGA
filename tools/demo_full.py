#!/usr/bin/env python
"""demo_full.py -- real-time full-range head pose demo with BPJDet head detection.

Same head-pose pipeline as demo.py, but the face detector (RetinaFace) is replaced
by BPJDet (the YOLOv5 body-head detector used in SemiUHPE_slim/image.py).  BPJDet
detects heads from any viewpoint (profile / back of head), which matches the
full-range DAD-3DHeads model.  The inference recipe follows SemiUHPE_slim/image.py:
letterbox -> BPJDet -> NMS for body (class 0) and head (class 1) -> part association
-> head bbox.

Options mirror demo.py, plus the BPJDet settings and an optional live recorder
(--save_vid).  A recorded video can be used in place of the camera with --video.

    python demo_full.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth \
        --network dinov3b --full_range --cam 0
    python demo_full.py ... --save_vid --vid_path output/videos/demo_full.mp4
    python demo_full.py ... --video output/videos/in.mp4 --save_vid
"""

import time
import os
import sys
import types
import argparse
import warnings

import numpy as np
import cv2
import torch
from torch.backends import cudnn
from torchvision import transforms
from PIL import Image

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.model_v1 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO
from src.model_v3 import SixDRepNetDINOPlus, SixDRepNetResNet, SixDRepNetResNetPlus
from src.fisher.fisher_utils import batch_torch_A_to_R
from src import utils

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BPJDET_DIR = os.path.join(ROOT, "BPJDet")

########################################################################################################
# python tools/demo_full.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth --network dinov3b --full_range --cam 0
# python tools/demo_full.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth --network dinov3b --full_range --cam 0 --save_vid

# python tools/demo_full.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth --network dinov3b --full_range --save_vid --vid_max_side 960 --video datasets/inputs/160422_ultimatum1-hd_00_02-Trim1.mp4
# python tools/demo_full.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth --network dinov3b --full_range --save_vid --vid_max_side 960 --video datasets/inputs/160422_ultimatum1-hd_00_02-Trim2.mp4
# python tools/demo_full.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth --network dinov3b --full_range --save_vid --vid_max_side 960 --video datasets/inputs/160422_ultimatum1-hd_00_06-Trim1.mp4
# python tools/demo_full.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth --network dinov3b --full_range --save_vid --vid_max_side 960 --video datasets/inputs/160422_ultimatum1-hd_00_06-Trim2.mp4

########################################################################################################

def _prepare_bpjdet():
    """Make the vendored BPJDet (YOLOv5) code importable on a modern Python.

    * utils/general.py imports pkg_resources (removed from setuptools >= 81): a
      minimal shim built on packaging.version is enough (only parse_version is used).
    * utils/plots.py checks for Arial.ttf at import time and would download it when
      missing: make PIL fall back to its default font instead (no network access, and
      nothing is written into the repository).
    """
    if BPJDET_DIR not in sys.path:
        sys.path.insert(0, BPJDET_DIR)

    try:
        import pkg_resources  # noqa: F401
    except Exception:
        import packaging.version as _pv
        shim = types.ModuleType("pkg_resources")
        shim.parse_version = lambda v: _pv.Version(str(v))
        shim.parse_requirements = lambda f: (_ for _ in ()).throw(
            NotImplementedError("pkg_resources is unavailable"))
        shim.require = lambda *a, **k: None
        sys.modules["pkg_resources"] = shim

    import PIL.ImageFont as _ImageFont
    _real_truetype = _ImageFont.truetype

    def _truetype(font=None, size=10, *a, **k):
        try:
            return _real_truetype(font, size, *a, **k)
        except Exception:
            return _ImageFont.load_default()

    _ImageFont.truetype = _truetype


_prepare_bpjdet()

from pathlib import Path                                         # noqa: E402
from utils.general import (                                      # noqa: E402
    check_img_size, non_max_suppression, scale_coords,
)
from utils.augmentations import letterbox                        # noqa: E402

transformations = transforms.Compose([transforms.ToTensor(),
                                      transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                           std=[0.229, 0.224, 0.225])])


def parse_args():
    parser = argparse.ArgumentParser(description='Head pose estimation with BPJDet head detection.')
    parser.add_argument('--gpu', dest='gpu_id', help='GPU device id to use [0]', default=0, type=int)
    parser.add_argument('--cam', dest='cam_id', help='Camera device id to use [0]', default=0, type=int)
    parser.add_argument('--video', dest='video', default='', type=str,
                        help='process a recorded video file instead of the camera (e.g. output/videos/in.mp4)')
    parser.add_argument('--snapshot', dest='snapshot', help='Name of model snapshot.', default='', type=str)
    parser.add_argument('--loss_type', default='Geodesic', help='Geodesic | MSE | Fisher | ', type=str)
    parser.add_argument('--network', default='repvgg',
                        help='repvgg | effnetv2s | effnetv2m | tinyvit | dinov3s | dinov3b | resnet50 | resnet101',
                        type=str)
    parser.add_argument('--full_range', action='store_true',
                        help='Does the network give a full_range head pose? Only apply to DAD3DHeads!')
    parser.add_argument('--tta', '--TAA', dest='tta', action='store_true',
                        help='test-time augmentation: also predict on the horizontally mirrored face crop '
                             'and average the two rotations on SO(3)')
    parser.add_argument('--save_vid', dest='save_vid', action='store_true',
                        help='record the live annotated frames to an MP4 video')
    parser.add_argument('--vid_path', dest='vid_path', default='',
                        help='output path for --save_vid '
                             '(default: output/videos/demo_full_<video-stem>_<timestamp>.mp4)')
    parser.add_argument('--vid_fps', dest='vid_fps', type=float, default=0.0,
                        help='video fps for --save_vid (default: input fps, or 20 if unknown)')
    parser.add_argument('--vid_max_side', dest='vid_max_side', type=int, default=0,
                        help='long side of the saved video in pixels (e.g. 720 for 720p); '
                             '0 = keep the input resolution; only downscales')
    # BPJDet
    # https://hf-mirror.com/HoyerChou/BPJDet/tree/main
    parser.add_argument('--det_weights', default='BPJDet/weights/ch_head_l_1536_e150_best_mMR.pt',
                        help='BPJDet head-detector checkpoint (ch_head_l_1536_e150_best_mMR.pt)')
    parser.add_argument('--det_imgsz', type=int, default=1536, help='BPJDet inference size')
    parser.add_argument('--det_conf', type=float, default=0.2,
                        help='BPJDet confidence threshold (0.5 is the reference value; the '
                             'default 0.2 also finds heads in close-up webcam views)')
    parser.add_argument('--det_iou', type=float, default=0.75, help='BPJDet NMS IoU threshold')
    parser.add_argument('--det_match_iou', type=float, default=0.6,
                        help='body-head association threshold (part-inside-body ratio)')
    parser.add_argument('--head_margin', type=float, default=0.15,
                        help='square crop margin around the head box (DAD-3DHeads eval uses 0.15)')
    return parser.parse_args()


def _resolve_det_weights(path):
    """Accept absolute, cwd-relative, MaGA-relative or BPJDet/weights/<name>."""
    if os.path.isabs(path) and os.path.isfile(path):
        return path
    cands = [path,
             os.path.join(HERE, path),
             os.path.join(BPJDET_DIR, path),
             os.path.join(BPJDET_DIR, "weights", os.path.basename(path)),
             os.path.join(ROOT, "BPJDet", "weights", os.path.basename(path)),
             os.path.join(ROOT, "weights", os.path.basename(path))]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def load_bpjdet(weights, device):
    """Load a BPJDet (YOLOv5) checkpoint without the torch >= 2.6 weights_only trap.

    The checkpoint stores the pickled model object, so ``torch.load``'s new default
    ``weights_only=True`` refuses it ("Unsupported global: numpy.core.multiarray");
    loading with ``weights_only=False`` is required and is done directly here, so
    the noisy attempt_load warning does not appear.
    """
    path = _resolve_det_weights(weights)
    if path is None:
        sys.exit(f"BPJDet weights not found: {weights}\n"
                 f"  looked next to the script, in BPJDet/ and in BPJDet/weights/;\n"
                 f"  pass --det_weights with the checkpoint path")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:                             # torch without the weights_only argument
        ckpt = torch.load(path, map_location=device)
    except Exception as exc:
        sys.exit(f"failed to load BPJDet weights {path}: {type(exc).__name__}: {exc}")
    model = ckpt.get("ema") or ckpt.get("model") if isinstance(ckpt, dict) else ckpt
    if model is None:
        sys.exit(f"failed to load BPJDet weights {path}: no 'model'/'ema' entry in the file")
    model = model.float()
    if hasattr(model, "fuse"):
        try:
            model = model.fuse()
        except Exception as exc:
            print(f"[warn] BPJDet fuse() failed ({exc}); continuing without fusion")
    model = model.eval()
    print(f"BPJDet weights loaded: {path}")
    return model


def cal_inside_iou(bigBox, smallBox):
    """Ratio of smallBox that lies inside bigBox (body-head association)."""
    [Ax0, Ay0, Ax1, Ay1] = bigBox[0:4]
    [Bx0, By0, Bx1, By1] = smallBox[0:4]
    W = min(Ax1, Bx1) - max(Ax0, Bx0)
    H = min(Ay1, By1) - max(Ay0, By0)
    if W <= 0 or H <= 0:
        return 0
    areaB = (Bx1 - Bx0) * (By1 - By0)
    return W * H / areaB


def post_process_batch(imgs, paths, shapes, body_dets, part_dets, num_offsets, match_iou_thres):
    """Port of SemiUHPE_slim/image.py: body boxes + associated head boxes."""
    batch_bboxes, batch_points, batch_scores = [], [], []
    for si, (bdet, pdet) in enumerate(zip(body_dets, part_dets)):
        nbody, npart = bdet.shape[0], pdet.shape[0]
        if nbody:
            path, shape = Path(paths[si]) if len(paths) else '', shapes[si][0]
            scores = bdet[:, 4].cpu().numpy()
            bboxes = scale_coords(imgs[si].shape[1:], bdet[:, :4], shape).round().cpu().numpy()
            points = scale_coords(imgs[si].shape[1:], bdet[:, -num_offsets:], shape).cpu().numpy()
            points = points.reshape((nbody, -1, 2))
            points = np.concatenate((points, np.zeros((nbody, points.shape[1], 5))), axis=-1)
            if npart:
                pdet[:, :4] = scale_coords(imgs[si].shape[1:], pdet[:, :4].clone(), shape)
                pdet_slim = pdet[:, :6].cpu().numpy()
                for (x1, y1, x2, y2, conf, cls) in pdet_slim:
                    p_xc, p_yc = np.mean((x1, x2)), np.mean((y1, y2))
                    part_pts = points[:, int(cls - 1)]
                    dist = np.linalg.norm(part_pts[:, :2] - np.array([[p_xc, p_yc]]), axis=-1)
                    pt_match = np.argmin(dist)
                    tmp_iou = cal_inside_iou(bboxes[pt_match], [x1, y1, x2, y2])
                    if conf > part_pts[pt_match][2] and tmp_iou > match_iou_thres:
                        part_pts[pt_match] = [p_xc, p_yc, conf, x1, y1, x2, y2]
            batch_bboxes.extend(bboxes)
            batch_points.extend(points)
            batch_scores.extend(scores)
    return batch_bboxes, batch_points, batch_scores


def detect_heads(model, frame, imgsz, stride, device, conf, iou, match_iou, num_offsets=2):
    """BPJDet body-head detection for one BGR frame -> list of head boxes [x1,y1,x2,y2]."""
    img = letterbox(frame, imgsz, stride=stride, auto=True)[0]      # letterboxed BGR
    img = img.transpose((2, 0, 1))[::-1]                             # HWC BGR -> CHW RGB
    img = np.ascontiguousarray(img)
    tensor = torch.from_numpy(img).to(device).float() / 255.0
    if tensor.ndim == 3:
        tensor = tensor[None]
    with torch.no_grad():
        out = model(tensor, augment=True, scales=[1])[0]
        body_dets = non_max_suppression(out, conf, iou, classes=[0], num_offsets=num_offsets)
        part_dets = non_max_suppression(out, conf, iou,
                                        classes=list(range(1, 1 + num_offsets // 2)),
                                        num_offsets=num_offsets)
    _, points, _ = post_process_batch(tensor, [], [[frame.shape[:2]]],
                                      body_dets, part_dets, num_offsets, match_iou)
    head_boxes = []
    for p in points:
        if p[0][2] > 0:                       # 0 -> no head part associated with the body
            head_boxes.append([float(v) for v in p[0][3:7]])
    if not head_boxes and part_dets and part_dets[0].shape[0]:
        # no body-head association (e.g. a close-up head without a visible body):
        # use the head-part boxes directly
        raw = part_dets[0][:, :4].clone()
        if points:                            # the association step already scaled them
            boxes = raw.cpu().numpy()
        else:
            boxes = scale_coords(tensor.shape[2:], raw, frame.shape[:2]).cpu().numpy()
        head_boxes = [[float(v) for v in b] for b in boxes]
    return head_boxes


def crop_head(frame_bgr, box, ad=0.15, size=224):
    """DAD-3DHeads eval crop: square crop with margin ``ad`` around the head box."""
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = (0.5 + ad) * (w + h) / 2.0
    nx1, ny1 = max(int(cx - half), 0), max(int(cy - half), 0)
    nx2, ny2 = min(int(cx + half), W - 1), min(int(cy + half), H - 1)
    if nx2 <= nx1 + 1 or ny2 <= ny1 + 1:
        nx1, ny1, nx2, ny2 = 0, 0, W - 1, H - 1
    crop = frame_bgr[ny1:ny2, nx1:nx2]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    canvas = np.zeros((side, side, 3), np.uint8)
    canvas[(side - ch) // 2:(side - ch) // 2 + ch,
           (side - cw) // 2:(side - cw) // 2 + cw] = crop
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR)
    return canvas, (nx1, ny1, nx2, ny2)


def average_rotations(R1, R2):
    """Chordal (Frobenius) mean of two batches of rotation matrices."""
    M = (R1 + R2).float()
    U, _, Vh = torch.linalg.svd(M)
    D = torch.eye(3, device=M.device, dtype=M.dtype).expand_as(M).clone()
    D[:, 2, 2] = torch.det(U @ Vh).sign()
    return U @ D @ Vh


class VideoSaver:
    """Write annotated live frames to MP4 (imageio + ffmpeg, OpenCV fallback)."""

    def __init__(self, path, fps=20.0, max_side=0):
        self.path = path
        self.fps = float(fps)
        self.max_side = int(max_side or 0)     # 0 -> keep the input resolution
        self.writer = None
        self.backend = None
        self.frames = 0
        self.size = None
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    def write(self, frame_bgr):
        if self.writer is None:
            h, w = frame_bgr.shape[:2]
            if self.max_side > 0 and max(h, w) > self.max_side:
                scale = self.max_side / float(max(h, w))
                h, w = int(round(h * scale)), int(round(w * scale))
            self.size = (max(h - h % 2, 2), max(w - w % 2, 2))   # H.264 yuv420p needs even sizes
            print(f"  video size: {self.size[1]}x{self.size[0]}")
            try:
                import imageio.v2 as imageio
                self.writer = imageio.get_writer(self.path, fps=self.fps, codec="libx264",
                                                 quality=8, macro_block_size=None,
                                                 pixelformat="yuv420p")
                self.backend = "imageio"
            except Exception as exc:
                print(f"[warn] imageio writer failed ({exc}); using cv2.VideoWriter")
                self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                              self.fps, (self.size[1], self.size[0]))
                self.backend = "cv2"
        if frame_bgr.shape[:2] != self.size:
            frame_bgr = cv2.resize(frame_bgr, (self.size[1], self.size[0]), interpolation=cv2.INTER_CUBIC)
        if self.backend == "imageio":
            self.writer.append_data(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        else:
            self.writer.write(frame_bgr)
        self.frames += 1

    def close(self):
        if self.writer is None:
            return
        if self.backend == "imageio":
            self.writer.close()
        else:
            self.writer.release()
        print(f"saved video: {self.path} ({self.frames} frames via {self.backend})")


if __name__ == '__main__':
    args = parse_args()
    cudnn.enabled = True
    gpu = args.gpu_id
    cam = args.cam_id
    device = torch.device(f"cuda:{gpu}")
    snapshot_path = args.snapshot

    if args.network == "repvgg":
        model = SixDRepNet(backbone_name='RepVGG-B1g2', backbone_file='',
            deploy=True, pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "effnetv2s":
        model = SixDRepNetEffNetV2(pretrained=False, gpu_id=gpu, model_name="S", loss_type=args.loss_type)
    if args.network == "effnetv2m":
        model = SixDRepNetEffNetV2(pretrained=False, gpu_id=gpu, model_name="M", loss_type=args.loss_type)
    if args.network == "tinyvit":
        model = SixDRepNetTinyViT(pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "dinov3s":
        model = SixDRepNetDINO(model_name="vits16", pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "dinov3b":
        model = SixDRepNetDINO(model_name="vitb16", pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "resnet50":
        model = SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R50", loss_type=args.loss_type)
    if args.network == "resnet101":
        model = SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R101", loss_type=args.loss_type)

    print('Loading head pose model weights.')
    saved_state_dict = torch.load(os.path.join(snapshot_path), map_location='cpu')
    if 'model_state_dict' in saved_state_dict:
        model.load_state_dict(saved_state_dict['model_state_dict'])
    else:
        model.load_state_dict(saved_state_dict)
    model.cuda(gpu).eval()

    print('Loading BPJDet head detector weights.')
    bpjdet = load_bpjdet(args.det_weights, device)
    bpjdet.eval()
    stride = int(bpjdet.stride.max())
    imgsz = check_img_size(args.det_imgsz, s=stride)

    if args.tta:
        print('TTA enabled: averaging each head with its horizontal mirror (2x inference).')

    if args.video:
        if not os.path.isfile(args.video):
            raise IOError(f"video file not found: {args.video}")
        cap = cv2.VideoCapture(args.video)
        source = args.video
    else:
        cap = cv2.VideoCapture(cam)
        source = f"camera {cam}"
    if not cap.isOpened():
        raise IOError(f"Cannot open {source}")
    print(f"input: {source}")

    saver = None
    if args.save_vid:
        fps = args.vid_fps if args.vid_fps > 0 else cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps != fps:
            fps = 20.0
        stem = os.path.splitext(os.path.basename(args.video))[0] + "_" if args.video else ""
        vid_path = args.vid_path or os.path.join(
            "output", "videos", time.strftime(f"demo_full_{stem}%Y%m%d_%H%M%S") + ".mp4")
        saver = VideoSaver(vid_path, fps, max_side=args.vid_max_side)
        print(f"recording to {vid_path} ({fps:.1f} fps)")

    last_heads = None
    hint_shown = False
    try:
        with torch.no_grad():
            while True:
                ret, frame = cap.read()
                if not ret:
                    if not args.video:
                        print("[warn] failed to read a frame; stopping")
                    break

                heads = detect_heads(bpjdet, frame, imgsz, stride, device,
                                     args.det_conf, args.det_iou, args.det_match_iou)
                if len(heads) != last_heads:
                    print(f"BPJDet heads: {len(heads)}")
                    last_heads = len(heads)
                if not heads and not hint_shown:
                    print("  (BPJDet is a body+head detector: keep the shoulders in view "
                          "or lower --det_conf, e.g. 0.1)")
                    hint_shown = True
                stop = False

                for head_box in heads:
                    crop, cbox = crop_head(frame, head_box, args.head_margin)
                    img = Image.fromarray(crop[:, :, ::-1]).convert('RGB')   # BGR -> RGB
                    img = transformations(img)
                    img = torch.Tensor(img[None, :]).cuda(gpu)

                    c = cv2.waitKey(1)
                    if c == 27:
                        stop = True
                        break

                    start = time.time()
                    if args.tta:
                        # mirroring the image mirrors the pose: undo with S R S,
                        # S = diag(-1,1,1)
                        pred_1 = model(img)
                        pred_2 = model(torch.flip(img, dims=[3]))
                        if args.loss_type == "Fisher":
                            pred_1 = batch_torch_A_to_R(pred_1.view(-1, 3, 3))
                            pred_2 = batch_torch_A_to_R(pred_2.view(-1, 3, 3))
                        S = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=pred_2.device,
                                                    dtype=pred_2.dtype))
                        R_pred = average_rotations(pred_1, S @ pred_2 @ S)
                    else:
                        R_pred = model(img)
                        if args.loss_type == "Fisher":
                            R_pred = batch_torch_A_to_R(R_pred.view(-1, 3, 3))
                    end = time.time()
                    print('Head pose estimation: %2f ms' % ((end - start)*1000.))

                    if args.full_range:
                        euler = utils.compute_euler_angles_from_rotation_matrices(
                            R_pred, full_range=True)*180/np.pi
                    else:
                        euler = utils.compute_euler_angles_from_rotation_matrices(
                            R_pred, full_range=False)*180/np.pi
                    p_pred_deg = euler[:, 0].cpu()
                    y_pred_deg = euler[:, 1].cpu()
                    r_pred_deg = euler[:, 2].cpu()

                    # head box from BPJDet, and the 3D pose cube anchored to the crop
                    cv2.rectangle(frame, (int(head_box[0]), int(head_box[1])),
                                  (int(head_box[2]), int(head_box[3])), (0, 200, 200), 1)
                    utils.plot_pose_cube(frame, y_pred_deg, p_pred_deg, r_pred_deg,
                        cbox[0] + int(.5*(cbox[2]-cbox[0])), cbox[1] + int(.5*(cbox[3]-cbox[1])),
                        size=max(cbox[2]-cbox[0], cbox[3]-cbox[1])*0.5)

                if saver is not None:
                    saver.write(frame)

                cv2.imshow("Demo", frame)
                if stop or (cv2.waitKey(5) & 0xFF) == 27:
                    break
    except KeyboardInterrupt:
        print("\nstopped by user")
    finally:
        cap.release()
        if saver is not None:
            saver.close()
        cv2.destroyAllWindows()
