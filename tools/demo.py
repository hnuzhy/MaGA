import time
import math
import re
import sys
import os
import argparse
import numpy as np
import cv2
import warnings
warnings.filterwarnings("ignore")
import torch
from torch.backends import cudnn
from torchvision import transforms
import matplotlib
from matplotlib import pyplot as plt
from PIL import Image
matplotlib.use('TkAgg')

from face_detection import RetinaFace
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.model_v1 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO
from src.model_v3 import SixDRepNetDINOPlus, SixDRepNetResNet, SixDRepNetResNetPlus
from src.fisher.fisher_utils import batch_torch_A_to_R
from src import utils

########################################################################################################
# python tools/demo.py --snapshot weights/official/6DRepNet_300W_LP_AFLW2000.pth --cam 0

# python tools/demo.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth --network dinov3b --full_range --cam 0
# python tools/demo.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth --network dinov3b --full_range --cam 0 --save_vid
# python tools/demo.py --snapshot output/routeK/DINOv3B_DAD3DHeads_bs32_e50_Geo_K4_lam0.5_beta1.0_feq_vf500/best.pth --network dinov3b --full_range --video output/videos/in.mp4 --save_vid
########################################################################################################
def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser(description='Head pose estimation using the 6DRepNet.')
    parser.add_argument('--gpu', dest='gpu_id', help='GPU device id to use [0]', default=0, type=int)
    parser.add_argument('--cam', dest='cam_id', help='Camera device id to use [0]', default=0, type=int)
    parser.add_argument('--video', dest='video', default='', type=str,
                        help='process a recorded video file instead of the camera (e.g. output/videos/in.mp4)')
    parser.add_argument('--snapshot', dest='snapshot', help='Name of model snapshot.', default='', type=str)
    parser.add_argument('--save_viz', dest='save_viz', help='Save images with pose cube.', default=False, type=bool)
    parser.add_argument('--save_vid', dest='save_vid', action='store_true', help='record the live annotated frames to an MP4 video')
    parser.add_argument('--vid_path', dest='vid_path', default='', help='output path for --save_vid '
                        '(default: output/videos/demo_<video-stem>_<timestamp>.mp4)')
    parser.add_argument('--vid_fps', dest='vid_fps', type=float, default=0.0, help='video fps for --save_vid (default: input fps, or 20 if unknown)')
    parser.add_argument('--vid_max_side', dest='vid_max_side', type=int, default=0,
                        help='long side of the saved video in pixels (e.g. 720 for 720p); '
                             '0 = keep the input resolution; only downscales')
    parser.add_argument('--loss_type', default='Geodesic', help='Geodesic | MSE | Fisher | ', type=str)
    parser.add_argument('--network', default='repvgg', help='repvgg | effnetv2s | effnetv2m | tinyvit | dinov3s | dinov3b ', type=str)
    parser.add_argument('--full_range', action='store_true', help='Does the network give a full_range head pose? Only apply to DAD3DHeads!')
    parser.add_argument('--tta', '--TAA', dest='tta', action='store_true',
                        help='test-time augmentation: also predict on the horizontally mirrored face crop '
                             'and average the two rotations on SO(3) (chordal mean). ~2x inference cost.')

    args = parser.parse_args()
    return args


class VideoSaver:
    """Write annotated live frames to MP4.

    Prefers imageio + ffmpeg (H.264, plays anywhere); falls back to OpenCV's
    mp4v writer when the ffmpeg backend is unavailable.
    """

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
            frame_bgr = cv2.resize(frame_bgr, (self.size[1], self.size[0]))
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


def average_rotations(R1, R2):
    """Chordal (Frobenius) mean of two batches of rotation matrices.

    Closed form: project the arithmetic mean back onto SO(3) with an SVD
    (orthogonal Procrustes). This is the maximum-likelihood estimate under
    isotropic noise and coincides with the geodesic (Karcher) mean to second
    order for the small spreads a horizontal flip produces, so no iterative
    optimisation is needed.
    """
    M = (R1 + R2).float()
    U, _, Vh = torch.linalg.svd(M)
    D = torch.eye(3, device=M.device, dtype=M.dtype).expand_as(M).clone()
    D[:, 2, 2] = torch.det(U @ Vh).sign()
    return U @ D @ Vh


transformations = transforms.Compose([transforms.Resize(224),
                                      transforms.CenterCrop(224),
                                      transforms.ToTensor(),
                                      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

if __name__ == '__main__':
    args = parse_args()
    cudnn.enabled = True
    gpu = args.gpu_id
    cam = args.cam_id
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
        model = SixDRepNetDINO(model_name="vitb16",pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "resnet50":
        model = SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R50", loss_type=args.loss_type)
    if args.network == "resnet101":
        model = SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R101", loss_type=args.loss_type)

    print('Loading model weights.')

    detector = RetinaFace(gpu_id=gpu)

    # Load snapshot
    saved_state_dict = torch.load(os.path.join(snapshot_path), map_location='cpu')

    if 'model_state_dict' in saved_state_dict:
        model.load_state_dict(saved_state_dict['model_state_dict'])
    else:
        model.load_state_dict(saved_state_dict)
    model.cuda(gpu)

    # Test the Model
    model.eval()  # Change model to 'eval' mode (BN uses moving mean/var).
    if args.tta:
        print('TTA enabled: averaging each face with its horizontal mirror (2x inference).')

    if args.video:
        if not os.path.isfile(args.video):
            raise IOError(f"video file not found: {args.video}")
        cap = cv2.VideoCapture(args.video)
        source = args.video
    else:
        cap = cv2.VideoCapture(cam)
        source = f"camera {cam}"

    # Check if the input is opened correctly
    if not cap.isOpened():
        raise IOError(f"Cannot open {source}")
    print(f"input: {source}")

    saver = None
    if args.save_vid:
        fps = args.vid_fps if args.vid_fps > 0 else cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps != fps:
            fps = 20.0
        stem = os.path.splitext(os.path.basename(args.video))[0].replace("%", "%%") + "_" \
            if args.video else ""
        vid_path = args.vid_path or os.path.join(
            "output", "videos", time.strftime(f"demo_{stem}%Y%m%d_%H%M%S") + ".mp4")
        saver = VideoSaver(vid_path, fps, max_side=args.vid_max_side)
        print(f"recording to {vid_path} ({fps:.1f} fps)")

    try:
        with torch.no_grad():
            while True:
                ret, frame = cap.read()
                if not ret:
                    if not args.video:
                        print("[warn] failed to read a frame; stopping")
                    break

                faces = detector(frame)
                stop = False

                for box, landmarks, score in faces:

                    # Print the location of each face in this image
                    if score < .95:
                        continue

                    x_min, y_min, x_max, y_max = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    bbox_width, bbox_height = abs(x_max - x_min), abs(y_max - y_min)

                    x_min = max(0, x_min-int(0.2*bbox_height))
                    y_min = max(0, y_min-int(0.2*bbox_width))
                    x_max = x_max+int(0.2*bbox_height)
                    y_max = y_max+int(0.2*bbox_width)

                    img = frame[y_min:y_max, x_min:x_max]
                    img = Image.fromarray(img)
                    img = img.convert('RGB')
                    img = transformations(img)

                    img = torch.Tensor(img[None, :]).cuda(gpu)

                    c = cv2.waitKey(1)
                    if c == 27:
                        stop = True
                        break

                    start = time.time()
                    if args.tta:
                        # view 1: as-is | view 2: horizontally mirrored crop. Mirroring
                        # the image mirrors the pose, so undo it with S R S,
                        # S = diag(-1,1,1) (equivalent to negating yaw and roll).
                        pred_1 = model(img)
                        pred_2 = model(torch.flip(img, dims=[3]))
                        if args.loss_type == "Fisher":
                            pred_1 = batch_torch_A_to_R(pred_1.view(-1, 3, 3))
                            pred_2 = batch_torch_A_to_R(pred_2.view(-1, 3, 3))
                        S = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=pred_2.device, dtype=pred_2.dtype))
                        R_pred = average_rotations(pred_1, S @ pred_2 @ S)
                    else:
                        R_pred = model(img)
                        if args.loss_type == "Fisher": R_pred = batch_torch_A_to_R(R_pred.view(-1, 3, 3))  # fisher_matrix --> rotation_matrix
                    end = time.time()
                    print('Head pose estimation: %2f ms' % ((end - start)*1000.))

                    if args.full_range: euler = utils.compute_euler_angles_from_rotation_matrices(R_pred, full_range=True)*180/np.pi
                    else: euler = utils.compute_euler_angles_from_rotation_matrices(R_pred, full_range=False)*180/np.pi
                    p_pred_deg = euler[:, 0].cpu()
                    y_pred_deg = euler[:, 1].cpu()
                    r_pred_deg = euler[:, 2].cpu()

                    # utils.draw_axis(frame, y_pred_deg, p_pred_deg, r_pred_deg, left+int(.5*(right-left)), top, size=100)
                    utils.plot_pose_cube(frame,  y_pred_deg, p_pred_deg, r_pred_deg,
                        x_min + int(.5*(x_max-x_min)), y_min + int(.5*(y_max-y_min)), size=bbox_width)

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
