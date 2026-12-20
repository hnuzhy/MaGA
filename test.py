import time
import math
import re
import sys
import os
import argparse
import cv2
import numpy as np
from tqdm import tqdm
from PIL import Image
import warnings
warnings.filterwarnings("ignore")
import torch
import torchvision
from torch.utils.data import DataLoader
from torch.backends import cudnn
from torchvision import transforms
from scipy.spatial.transform import Rotation
from pytorch3d import transforms as trans
from src.model_v1 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO
from src.model_v3 import SixDRepNetDINOPlus, SixDRepNetResNet, SixDRepNetResNetPlus
# from src.model_v2 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO
from src.fisher.fisher_utils import batch_torch_A_to_R
from src import utils
from src import datasets


########################################################################################################
def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser(
        description='Head pose estimation using the 6DRepNet.')
    parser.add_argument('--gpu', dest='gpu_id', help='GPU device id to use [0]', default=0, type=int)
    parser.add_argument('--data_dir', dest='data_dir', help='Directory path for data.', default='datasets/AFLW2000', type=str)
    parser.add_argument('--filename_list', dest='filename_list', help='Path to text file containing relative paths for every example.',
                        default='datasets/AFLW2000/files.txt', type=str)  # datasets/BIWI_noTrack.npz
    parser.add_argument('--snapshot', dest='snapshot', help='Name of model snapshot.', default='', type=str)
    parser.add_argument('--batch_size', dest='batch_size', help='Batch size.', default=64, type=int)
    parser.add_argument('--show_viz', '--verbose', action='store_true', help='Save images with pose cube.')
    parser.add_argument('--dataset', dest='dataset', help='Dataset type.', default='AFLW2000', type=str)
    parser.add_argument('--loss_type', default='Geodesic', help='Geodesic | MSE | Fisher | ', type=str)
    parser.add_argument('--network', default='repvgg', help='repvgg | effnetv2s | effnetv2m | tinyvit | dinov3s | dinov3b | resnet50 | resnet101 ', type=str)
    parser.add_argument('--tta', '--TAA', dest='tta', action='store_true',
                        help='test-time augmentation: also predict on the horizontally mirrored image and '
                             'average the two rotations on SO(3) (chordal mean). ~2x inference cost.')
    parser.add_argument('--emb_dim', dest='emb_dim', type=int, default=0,
                        help='Class-embedding dimension used at training time (0 = none). '
                             'Must match the checkpoint for Pascal3D+ models.')
    parser.add_argument('--n_classes', dest='n_classes', type=int, default=13,
                        help='Number of classes of the class embedding (Pascal3D+: 13 = 12 classes + unused 0).')
    parser.add_argument('--ipdf_adj', dest='ipdf_adj', action='store_true',
                        help='Pascal3D+ split protocol used at training time (test = ImageNet-val by default, '
                             'test = PASCAL-val with this flag).')
    parser.add_argument('--voc_train', dest='voc_train', action='store_true',
                        help='Pascal3D+: match the training-time --voc_train setting.')
    parser.add_argument('--mocov2', dest='mocov2', action='store_true',
                        help='Accepted for command-line compatibility with train.py. It has no effect '
                             'here: every weight comes from --snapshot.')

    args = parser.parse_args()
    return args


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

def load_filtered_state_dict(model, snapshot):
    # By user apaszke from discuss.pytorch.org
    model_dict = model.state_dict()
    snapshot = {k: v for k, v in snapshot.items() if k in model_dict}
    model_dict.update(snapshot)
    model.load_state_dict(model_dict)

if __name__ == '__main__':
    args = parse_args()
    cudnn.enabled = True
    gpu = args.gpu_id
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
        if args.emb_dim > 0:
            model = SixDRepNetDINOPlus(model_name="vits16", pretrained=False, gpu_id=gpu,
                                       loss_type=args.loss_type, n_classes=args.n_classes,
                                       emb_dim=args.emb_dim)
        else:
            model = SixDRepNetDINO(model_name="vits16", pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "dinov3b":
        if args.emb_dim > 0:
            model = SixDRepNetDINOPlus(model_name="vitb16", pretrained=False, gpu_id=gpu,
                                       loss_type=args.loss_type, n_classes=args.n_classes,
                                       emb_dim=args.emb_dim)
        else:
            model = SixDRepNetDINO(model_name="vitb16",pretrained=False, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "resnet50":
        if args.emb_dim > 0:
            model = SixDRepNetResNetPlus(pretrained=False, gpu_id=gpu, model_name="R50",
                                         loss_type=args.loss_type, n_classes=args.n_classes,
                                         emb_dim=args.emb_dim)
        else:
            model = SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R50", loss_type=args.loss_type)
    if args.network == "resnet101":
        if args.emb_dim > 0:
            model = SixDRepNetResNetPlus(pretrained=False, gpu_id=gpu, model_name="R101",
                                         loss_type=args.loss_type, n_classes=args.n_classes,
                                         emb_dim=args.emb_dim)
        else:
            model = SixDRepNetResNet(pretrained=False, gpu_id=gpu, model_name="R101", loss_type=args.loss_type)

    print('Loading data.')

    # transformations = transforms.Compose([transforms.Resize(256),
    #                                       transforms.CenterCrop(224), transforms.ToTensor(),
    #                                       transforms.Normalize(mean=[0.485, 0.456, 0.406], 
    #                                       std=[0.229, 0.224, 0.225])])

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transformations = transforms.Compose([transforms.ToTensor(), normalize])  # adjusted into this in 2026-11-10

    pose_dataset = datasets.getDataset(args.dataset, args.data_dir, args.filename_list, transformations,
                                       train_mode = False, ipdf_adj=args.ipdf_adj, voc_train=args.voc_train)
    is_pascal = getattr(pose_dataset, 'returns_class_idx', False)
    test_loader = torch.utils.data.DataLoader(dataset=pose_dataset, batch_size=args.batch_size, num_workers=2, pin_memory=True, drop_last=False)

    # Load snapshot
    saved_state_dict = torch.load(snapshot_path, map_location='cpu', weights_only=True)

    if 'model_state_dict' in saved_state_dict:
        model.load_state_dict(saved_state_dict['model_state_dict'])
    else:
        model.load_state_dict(saved_state_dict)    
    model.cuda(gpu)

    # Test the Model
    model.eval()  # Change model to 'eval' mode (BN uses moving mean/var).

    # ---- PASCAL3D+ (object rotation) evaluation path ------------------------
    # The object-rotation literature reports per-class median angular error
    # (mean over the 12 classes) and Acc@30/15/7.5, not the euler MAE, so this
    # dataset gets its own reporting path and then exits.
    if is_pascal:
        from src.loss import GeodesicLoss, FisherMatrixLoss
        from src.metrics_pascal import evaluate_pascal
        crit = FisherMatrixLoss().cuda(gpu) if args.loss_type == 'Fisher' else GeodesicLoss().cuda(gpu)
        if args.tta:
            print('[note] --tta is not applied on the PASCAL3D+ path')
        stats = evaluate_pascal(model, test_loader, crit, gpu, loss_type=args.loss_type,
                                emb_dim=args.emb_dim, n_classes=args.n_classes, verbose=True)
        a, e = stats['all'], stats['easy']
        print('[All: %d]        Mean Median: %.4f | Acc@30/15/7.5: %.4f/%.4f/%.4f | loss %.4f'
              % (a['n'], a['mean_median'], a['acc30'], a['acc15'], a['acc7_5'], stats['loss']))
        print('[Easy (n=%d)]    Mean Median: %.4f | Acc@30/15/7.5: %.4f/%.4f/%.4f'
              % (e['n'], e['mean_median'], e['acc30'], e['acc15'], e['acc7_5']))
        raise SystemExit(0)

    if args.tta:
        print('TTA enabled: averaging the prediction with its horizontal mirror (2x inference).')
    
    total = 0
    yaw_error = pitch_error = roll_error = .0
    v1_err = v2_err = v3_err = .0
    err_rot_list, err_relative_deg_list = [], []

    with torch.no_grad():
        
        time_list = []
        for i, (images, r_label, cont_labels, name) in enumerate(tqdm(test_loader)):
            images = torch.Tensor(images).cuda(gpu)
            total += cont_labels.size(0)
            
            # if i == 300: break
            
            # gt matrix
            R_gt = r_label.cuda(gpu)

            # gt euler
            # y_gt_deg = cont_labels[:, 0].float()*180/np.pi
            # p_gt_deg = cont_labels[:, 1].float()*180/np.pi
            # r_gt_deg = cont_labels[:, 2].float()*180/np.pi
            y_gt_deg = cont_labels[:, 0]*180/np.pi
            p_gt_deg = cont_labels[:, 1]*180/np.pi
            r_gt_deg = cont_labels[:, 2]*180/np.pi
            
            start_time = time.time()
            
            if args.tta:
                # view 1: as-is | view 2: horizontally mirrored. Mirroring the
                # image mirrors the pose, so undo it with S R S, S = diag(-1,1,1)
                # (equivalent to negating yaw and roll).
                pred_1 = model(images)
                pred_2 = model(torch.flip(images, dims=[3]))
                if args.loss_type == "Fisher":
                    pred_1 = batch_torch_A_to_R(pred_1.view(-1, 3, 3))
                    pred_2 = batch_torch_A_to_R(pred_2.view(-1, 3, 3))
                S = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=pred_2.device, dtype=pred_2.dtype))
                R_pred = average_rotations(pred_1, S @ pred_2 @ S)
            else:
                R_pred = model(images)
                if args.loss_type == "Fisher": R_pred = batch_torch_A_to_R(R_pred.view(-1, 3, 3))  # fisher_matrix --> rotation_matrix

            if args.dataset == 'DAD3DHeads':
                euler = utils.compute_euler_angles_from_rotation_matrices(R_pred, full_range=True)*180/np.pi

                err_rad = trans.so3_relative_angle(R_pred, R_gt)
                err_deg = torch.rad2deg(err_rad).detach().cpu().numpy()  # (bs,)
                err_relative_deg_list.append(err_deg)
                
                # https://github.com/PinataFarms/DAD-3DHeads/blob/main/dad_3dheads_benchmark/benchmark.py#L74
                R_dist = (R_pred @ R_gt.transpose(1, 2)).detach().cpu().numpy()  # (bs, 3, 3)
                temp_err_rot_list = []
                for idx in range(R_dist.shape[0]):
                    err_rot = np.linalg.norm(np.eye(3) - R_dist[idx], "fro")
                    temp_err_rot_list.append(err_rot)
                err_rot_list.append(temp_err_rot_list)  # (bs,)

            else:
                euler = utils.compute_euler_angles_from_rotation_matrices(R_pred, full_range=False)*180/np.pi
            p_pred_deg = euler[:, 0].cpu()  # range (-90, 90)
            y_pred_deg = euler[:, 1].cpu()  # range (-180, 180)
            r_pred_deg = euler[:, 2].cpu()  # range (-90, 90)

            end_time = time.time()
            time_list.append(end_time - start_time)

            # R_pred = R_pred.cpu()
            # v1_err += torch.sum(torch.acos(torch.clamp(
                # torch.sum(R_gt[:, 0] * R_pred[:, 0], 1), -1, 1)) * 180/np.pi)
            # v2_err += torch.sum(torch.acos(torch.clamp(
                # torch.sum(R_gt[:, 1] * R_pred[:, 1], 1), -1, 1)) * 180/np.pi)
            # v3_err += torch.sum(torch.acos(torch.clamp(
                # torch.sum(R_gt[:, 2] * R_pred[:, 2], 1), -1, 1)) * 180/np.pi)
    
            if args.dataset == 'DAD3DHeads':
                pitch_error += torch.sum(torch.min(torch.stack((torch.abs(p_gt_deg - p_pred_deg), 
                    torch.abs(p_pred_deg + 360 - p_gt_deg), torch.abs(p_pred_deg - 360 - p_gt_deg))), 0)[0])
                yaw_error += torch.sum(torch.min(torch.stack((torch.abs(y_gt_deg - y_pred_deg), 
                    torch.abs(y_pred_deg + 360 - y_gt_deg), torch.abs(y_pred_deg - 360 - y_gt_deg))), 0)[0])
                roll_error += torch.sum(torch.min(torch.stack((torch.abs(r_gt_deg - r_pred_deg), 
                    torch.abs(r_pred_deg + 360 - r_gt_deg), torch.abs(r_pred_deg - 360 - r_gt_deg))), 0)[0])
            else:
                pitch_error += torch.sum(torch.min(torch.stack((torch.abs(p_gt_deg - p_pred_deg), torch.abs(p_pred_deg + 360 - p_gt_deg), 
                    torch.abs(p_pred_deg - 360 - p_gt_deg), torch.abs(p_pred_deg + 180 - p_gt_deg), torch.abs(p_pred_deg - 180 - p_gt_deg))), 0)[0])
                yaw_error += torch.sum(torch.min(torch.stack((torch.abs(y_gt_deg - y_pred_deg), torch.abs(y_pred_deg + 360 - y_gt_deg), 
                    torch.abs(y_pred_deg - 360 - y_gt_deg), torch.abs(y_pred_deg + 180 - y_gt_deg), torch.abs(y_pred_deg - 180 - y_gt_deg))), 0)[0])
                roll_error += torch.sum(torch.min(torch.stack((torch.abs(r_gt_deg - r_pred_deg), torch.abs(r_pred_deg + 360 - r_gt_deg), 
                    torch.abs(r_pred_deg - 360 - r_gt_deg), torch.abs(r_pred_deg + 180 - r_gt_deg), torch.abs(r_pred_deg - 180 - r_gt_deg))), 0)[0])
    
            if args.show_viz:
                name = name[0]
                if args.dataset == 'AFLW2000':
                    cv2_img = cv2.imread(os.path.join(args.data_dir, name + '.jpg'))
                elif args.dataset == 'DAD3DHeads':
                    cv2_img = cv2.imread(name)  # the abs file path under datasets/DAD3DHeads/
                elif args.dataset == 'BIWI':
                    vis = np.uint8(name)
                    h,w,c = vis.shape
                    vis2 = cv2.CreateMat(h, w, cv2.CV_32FC3)
                    vis0 = cv2.fromarray(vis)
                    cv2.CvtColor(vis0, vis2, cv2.CV_GRAY2BGR)
                    cv2_img = cv2.imread(vis2)

                utils.draw_axis(cv2_img, y_pred_deg[0], p_pred_deg[0], r_pred_deg[0], tdx=200, tdy=200, size=100)
                #utils.plot_pose_cube(cv2_img, y_pred_deg[0], p_pred_deg[0], r_pred_deg[0], size=200)
                cv2.imshow("Test", cv2_img)
                cv2.waitKey(5)
                cv2.imwrite(os.path.join('output/img/',name+'.png'), cv2_img)
        
        print("Inference time per image: ", sum(time_list) / len(time_list))
                    
        print('[Total heads: %d] Yaw: %.4f, Pitch: %.4f, Roll: %.4f, MAE: %.4f' % (total,
            yaw_error / total, pitch_error / total, roll_error / total,
            (yaw_error + pitch_error + roll_error) / (total * 3)))
        
        # print('Vec1: %.4f, Vec2: %.4f, Vec3: %.4f, VMAE: %.4f' % (
        #     v1_err / total, v2_err / total, v3_err / total,
        #     (v1_err + v2_err + v3_err) / (total * 3)))

        if len(err_rot_list) != 0:  # only for full-range rotation_matrix based datasets like DAD-3DHeads
            err_relative_deg_list = np.concatenate(err_relative_deg_list, 0)
            e_deg = np.mean(err_relative_deg_list)
            err_rot_list = np.concatenate(err_rot_list, 0)
            e_rot = np.mean(err_rot_list)
            print(f'[Full-range HPE] Relative Angle mean: {e_deg:.4f}; Rotation Matrix mean: {e_rot:.4f}')

