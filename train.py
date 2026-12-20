import time
import math
import re
import sys
import os
import atexit
import random
import argparse
import numpy as np
import cv2
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
from torch.backends import cudnn
from torchvision import transforms
from PIL import Image

from src.func import _Tee, _restore_stdout
from src.func import load_filtered_state_dict, convert_best, evaluate
from src.loss import GeodesicLoss, FisherMatrixLoss, GeodesicLossRouteK, FisherMatrixLossRouteK
from src.model_v1 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO
from src.model_v3 import SixDRepNetDINOPlus, SixDRepNetResNet, SixDRepNetResNetPlus
from src.metrics_pascal import evaluate_pascal
# from src.model_v2 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO
from src import utils
from src import datasets


########################################################################################################
def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser( description='Head pose estimation using the 6DRepNet.')
    parser.add_argument( '--gpu', dest='gpu_id', help='GPU device id to use [0]', default=0, type=int)
    parser.add_argument( '--num_epochs', dest='num_epochs', help='Maximum number of training epochs.', default=80, type=int)
    parser.add_argument( '--batch_size', dest='batch_size', help='Batch size.', default=80, type=int)
    parser.add_argument( '--lr', dest='lr', help='Base learning rate.', default=0.0001, type=float)
    parser.add_argument( '--scheduler', default=False, type=lambda x: (str(x).lower() == 'true'))
    parser.add_argument( '--loss_type', default='Geodesic', help='Geodesic | MSE | Fisher | ', type=str)
    parser.add_argument( '--network', default='repvgg', help='repvgg | effnetv2s | effnetv2m | tinyvit | dinov3s | dinov3b | resnet50 | resnet101', type=str)
    parser.add_argument( '--dataset', dest='dataset', help='Dataset type.', default='Pose_300W_LP', type=str) # Pose_300W_LP
    parser.add_argument( '--data_dir', dest='data_dir', help='Directory path for data.', default='datasets/300W_LP', type=str) # BIWI_70_30_train.npz
    parser.add_argument( '--filename_list', dest='filename_list', help='Path to text file containing relative paths for every example.',
        default='datasets/300W_LP/files.txt', type=str) # BIWI_70_30_train.npz #300W_LP/files.txt
    parser.add_argument( '--snapshot', dest='snapshot', help='Path of model snapshot.', default='', type=str)
    parser.add_argument( "--out_dir", default="output/")
    parser.add_argument( '--K', dest='K', help='Number of augmented views per image (route 1 consistency '
                        'training; 1 = the original single-view training). Supported by BIWI, Pose_300W_LP '
                        'and Pose_DAD3DHeads.',
                        default=1, type=int)
    parser.add_argument( '--lam', dest='lam', help='Weight of the compactness (view-agreement) term when K > 1.',
                        default=0.5, type=float)
    parser.add_argument( '--beta', dest='beta',
                        help='Weight of the per-view supervision term mean_k d(R_k, R_gt) '
                             '(Geodesic route-K only). A supervised term, so it lives on the same '
                             'scale as the fused term and defaults to 1.0; use 0 to reproduce the '
                             'original two-term loss exactly.',
                        default=1.0, type=float)
    parser.add_argument( '--fuse_mode', dest='fuse_mode',
                        help='Fisher route-K fusion: average | split | split_sum | entropy_view | entropy_fuse '
                             '(ignored when K == 1 or loss_type is not Fisher).',
                        default='average', type=str)
    parser.add_argument( '--tau', dest='tau', help='Temperature of the entropy-based view weights.',
                        default=0.5, type=float)
    parser.add_argument( '--use_compact', dest='use_compact', action='store_true',
                        help='Add the compactness term to the Fisher route-K loss '
                             '(the geodesic route always includes it).')
    parser.add_argument( '--flip_equivariant', dest='flip_equivariant', action='store_true',
                        help='Fixed flip composition: the second half of the K views is horizontally '
                             'mirrored by the dataset and un-mirrored again in the loss (S R S), so the '
                             'compactness term becomes an explicit flip-equivariance constraint. '
                             'Off by default; requires K >= 2.')
    # ---------------- Pascal3D+ / object rotation ---------------------------
    parser.add_argument( '--emb_dim', dest='emb_dim', type=int, default=0,
                        help='Dimension of the class embedding (0 = no class conditioning, the default). '
                             'Only implemented for dinov3s / dinov3b / resnet50 / resnet101. '
                             'PASCAL3D+ uses 12 (12 object classes).')
    parser.add_argument( '--n_classes', dest='n_classes', type=int, default=13,
                        help='Number of classes for the class embedding. PASCAL3D+ has 12 classes and '
                             'the indices run 1..12, so the table size is 13 (index 0 unused).')
    parser.add_argument( '--ipdf_adj', dest='ipdf_adj', action='store_true',
                        help='PASCAL3D+ split protocol: False (default) -> test = ImageNet-val '
                             '(Probabilistic Orientation / RPMG / Laplace); True -> test = PASCAL-val '
                             '(Implicit-PDF / RotationNormFlow / Image2Sphere).')
    parser.add_argument( '--voc_train', dest='voc_train', action='store_true',
                        help='PASCAL3D+: also use the extra PASCAL (or ImageNet-test) images for training.')
    parser.add_argument( '--mocov2', dest='mocov2', action='store_true',
                        help='ResNet-50 only: initialise the backbone from the MoCo v2 checkpoint '
                             '(weights/res50_moco_v2_800ep_pretrain.pth) instead of the '
                             'torchvision ImageNet weights.')

    # ---------------- periodic validation / best-checkpoint selection -------
    parser.add_argument( '--val_frequency', dest='val_frequency', type=int, default=0,
                        help='Run a validation pass every N training iterations (global counter, across epochs). '
                             '0 disables validation and keeps the original epoch-based saving.')
    parser.add_argument( '--val_dataset', dest='val_dataset', default='AFLW2000', type=str,
                        help='Dataset used for validation (e.g. 300W_LP -> AFLW2000).')
    parser.add_argument( '--val_data_dir', dest='val_data_dir', default='datasets/AFLW2000', type=str)
    parser.add_argument( '--val_filename_list', dest='val_filename_list',
                        default='datasets/AFLW2000/files.txt', type=str)
    parser.add_argument( '--val_batch_size', dest='val_batch_size', type=int, default=0,
                        help='Batch size for validation; 0 means use --batch_size.')
    parser.add_argument( '--val_limit', dest='val_limit', type=int, default=0,
                        help='Only use the first N validation batches (0 = the whole set). Useful to keep the '
                             'validation cheap when it runs every few hundred iterations.')
    parser.add_argument( '--val_workers', dest='val_workers', type=int, default=0,
                        help='DataLoader workers for validation (0 keeps it in the main process).')
    parser.add_argument( '--seed', dest='seed', type=int, default=0,
                        help='Random seed for this run (python / numpy / torch / cuda). Independent runs with '
                             'different seeds give the seed variance used to judge whether a change is real. '
                             'The seed is appended to the run directory name so runs never overwrite each other.')
    parser.add_argument( '--no_convert', dest='no_convert', action='store_true',
                        help='Do not convert best.pth into an inference model at the end of training '
                             '(by default it is converted the same way tools/convert_v2.py does it).')

    args = parser.parse_args()
    return args


def set_seed(seed):
    """Seed every RNG that influences a run (python / numpy / torch / cuda).

    Weight initialisation, the order of the shuffling and every augmentation
    drawn with ``np.random`` inside the dataset all become reproducible, so two
    runs that differ only in ``--seed`` are two genuinely independent samples
    of the same recipe -- which is exactly what the seed-variance experiment
    needs. DataLoader workers are seeded by torch itself (base_seed + worker_id).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == '__main__':

    args = parse_args()
    if args.seed != 0: set_seed(args.seed)
    cudnn.enabled = True
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    gpu = args.gpu_id
    b_scheduler = args.scheduler

    if not os.path.exists(args.out_dir): os.makedirs(args.out_dir)

    if args.network == "repvgg":
        model_type = "RepVGG"
        model = SixDRepNet(backbone_name='RepVGG-B1g2', backbone_file='weights/RepVGG-B1g2-train.pth', 
            deploy=False, pretrained=True, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "effnetv2s":
        model_type = "EffNetV2S"
        model = SixDRepNetEffNetV2(pretrained=True, gpu_id=gpu, model_name="S", loss_type=args.loss_type)
    if args.network == "effnetv2m":
        model_type = "EffNetV2M"
        model = SixDRepNetEffNetV2(pretrained=True, gpu_id=gpu, model_name="M", loss_type=args.loss_type)
    if args.network == "tinyvit":
        model_type = "TinyViT"
        model = SixDRepNetTinyViT(pretrained=True, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "dinov3s":
        model_type = "DINOv3S"
        if args.emb_dim > 0:
            model = SixDRepNetDINOPlus(model_name="vits16", pretrained=True, gpu_id=gpu,
                                       loss_type=args.loss_type, n_classes=args.n_classes,
                                       emb_dim=args.emb_dim)
        else:
            model = SixDRepNetDINO(model_name="vits16", pretrained=True, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "dinov3b":
        model_type = "DINOv3B"
        if args.emb_dim > 0:
            model = SixDRepNetDINOPlus(model_name="vitb16", pretrained=True, gpu_id=gpu,
                                       loss_type=args.loss_type, n_classes=args.n_classes,
                                       emb_dim=args.emb_dim)
        else:
            model = SixDRepNetDINO(model_name="vitb16",pretrained=True, gpu_id=gpu, loss_type=args.loss_type)
    if args.network == "resnet50":
        model_type = "ResNet50"
        if args.emb_dim > 0:
            model = SixDRepNetResNetPlus(pretrained=True, gpu_id=gpu, model_name="R50",
                                         loss_type=args.loss_type, n_classes=args.n_classes,
                                         emb_dim=args.emb_dim, mocov2=args.mocov2)
        else:
            model = SixDRepNetResNet(pretrained=True, gpu_id=gpu, model_name="R50",
                                     loss_type=args.loss_type, mocov2=args.mocov2)
    if args.network == "resnet101":
        model_type = "ResNet101"
        if args.emb_dim > 0:
            model = SixDRepNetResNetPlus(pretrained=True, gpu_id=gpu, model_name="R101",
                                         loss_type=args.loss_type, n_classes=args.n_classes,
                                         emb_dim=args.emb_dim, mocov2=args.mocov2)
        else:
            model = SixDRepNetResNet(pretrained=True, gpu_id=gpu, model_name="R101",
                                     loss_type=args.loss_type, mocov2=args.mocov2)


    # summary_name = '{}_{}_bs{}_e{}'.format('SixDRepNet', args.dataset, args.batch_size, args.num_epochs)
    summary_name = '{}_{}_bs{}_e{}_{}'.format(model_type, args.dataset, args.batch_size, args.num_epochs, args.loss_type[:3])
    if args.K > 1:
        summary_name += '_K{}_lam{}'.format(args.K, args.lam)
        # only tagged when the per-view term is active (Geodesic only), so that
        # runs of the original two-term loss keep their historical directory name
        if args.loss_type == "Geodesic" and args.beta != 0:
            summary_name += '_beta{}'.format(args.beta)
        if args.flip_equivariant: summary_name += '_feq'
        if args.loss_type == "Fisher":
            summary_name += '_{}'.format(args.fuse_mode)
            if args.fuse_mode.startswith('entropy'): summary_name += '_tau{}'.format(args.tau)
            if args.use_compact: summary_name += '_compact'
    if args.val_frequency > 0:
        summary_name += '_vf{}'.format(args.val_frequency)
    if args.emb_dim > 0:
        summary_name += '_emb{}'.format(args.emb_dim)
    if args.ipdf_adj:
        summary_name += '_ipdf'
    if args.voc_train:
        summary_name += '_voc'
    if args.mocov2:
        summary_name += '_moco'
    # always part of the name: seed 0 must not write into a run directory that
    # was produced by an earlier (pre-seed) experiment
    if args.seed != 0: summary_name += '_s{}'.format(args.seed)
        
    run_dir = '{}/{}'.format(args.out_dir, summary_name)
    if not os.path.exists(run_dir): os.makedirs(run_dir)

    # ---- mirror everything printed from here on into <run_dir>/logs.txt -----
    log_path = os.path.join(run_dir, 'logs.txt')
    _log_tee = _Tee(log_path, stream=sys.stdout)   # keep pipes/redirections working
    sys.stdout = _log_tee
    atexit.register(_restore_stdout, _log_tee)
    print('=' * 100)
    print('run dir : {}'.format(run_dir))
    print('command : {}'.format(' '.join(sys.argv)))
    print('started : {}'.format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    print('=' * 100)


    if not args.snapshot == '':
        saved_state_dict = torch.load(args.snapshot)
        model.load_state_dict(saved_state_dict['model_state_dict'])

    print('Loading data...')

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # transformations = transforms.Compose([transforms.RandomResizedCrop(size=224, scale=(0.8,1)), transforms.ToTensor(), normalize])
    transformations = transforms.Compose([transforms.RandomResizedCrop(size=224, scale=(0.8,1.25)), transforms.ToTensor(), normalize])  # 1 --> 1.25 in 2026-11-10

    if args.flip_equivariant and args.K < 2:
        raise SystemExit('--flip_equivariant needs K >= 2 (there is no flip pair to build otherwise)')
    if args.mocov2 and args.network not in ("resnet50", "resnet101"):
        raise SystemExit('--mocov2 only applies to --network resnet50 / resnet101')

    pose_dataset = datasets.getDataset(args.dataset, args.data_dir, args.filename_list, transformations,
                                       K=args.K, flip_views=args.flip_equivariant,
                                       ipdf_adj=args.ipdf_adj, voc_train=args.voc_train)
    # Pascal3D+ packs [class_idx, is_hard, 0] into the third slot
    is_pascal = getattr(pose_dataset, 'returns_class_idx', False)
    train_loader = torch.utils.data.DataLoader(dataset=pose_dataset, batch_size=batch_size, 
        shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True)

    # ---- validation loader: deterministic, single view, same pipeline as test_v2.py
    val_loader = None
    if args.val_frequency > 0:
        val_tf = transforms.Compose([transforms.ToTensor(), normalize])   # cropping already happens inside the dataset
        val_dataset = datasets.getDataset(args.val_dataset, args.val_data_dir, args.val_filename_list, val_tf,
                                          train_mode=False, K=1, ipdf_adj=args.ipdf_adj, voc_train=args.voc_train)
        val_loader = torch.utils.data.DataLoader(dataset=val_dataset,
            batch_size=args.val_batch_size if args.val_batch_size > 0 else batch_size,
            shuffle=False, num_workers=args.val_workers, pin_memory=True, drop_last=False)
        is_dad = (args.val_dataset == 'DAD3DHeads')
        is_pascal = getattr(val_dataset, 'returns_class_idx', False)
        print('Validation: every {} iterations on {} ({} images{})'.format(
            args.val_frequency, args.val_dataset, len(val_dataset),
            ', first {} batches'.format(args.val_limit) if args.val_limit > 0 else ''))
        if is_pascal:
            print('  [note] PASCAL3D+ protocol: training on train+val, selecting best.pth on the test '
                  'split (train_all=True, as in the previous work).')
        if args.val_dataset == 'AFLW2000':
            print('  [note] best.pth is selected on this set. If it is your *test* set, the number you '
                  'report from it is an optimistic (oracle) estimate -- prefer a held-out split for '
                  'model selection and use this only as an upper bound.')

    model.cuda(gpu)
    if args.K > 1:
        # route 1: K augmented views of the same image, fused on SO(3)
        if args.loss_type == "Geodesic":
            crit = GeodesicLossRouteK(K=args.K, lam=args.lam, flip_equivariant=args.flip_equivariant,
                                      beta=args.beta).cuda(gpu)
        if args.loss_type == "MSE": raise NotImplementedError('MSE loss is not implemented for K > 1 (route 1)')
        if args.loss_type == "Fisher":
            crit = FisherMatrixLossRouteK(K=args.K, lam=args.lam, fuse_mode=args.fuse_mode, tau=args.tau,
                                          use_compact=args.use_compact, flip_equivariant=args.flip_equivariant).cuda(gpu)
        print('Route-1 consistency training: K={}, lam={}'.format(args.K, args.lam))
        if args.loss_type == "Geodesic":
            print('  per-view supervision term: beta={} (mean_k d(R_k, R_gt); 0 disables it)'.format(args.beta))
        if args.loss_type == "Fisher":
            print('  fisher fuse_mode={}, tau={}, use_compact={}'.format(args.fuse_mode, args.tau, args.use_compact))
        if args.flip_equivariant:
            print('  flip-equivariant composition: views [{}:{}] are mirrored and un-mirrored in the loss'
                  .format(args.K // 2, args.K))
    else:
        if args.loss_type == "Geodesic": crit = GeodesicLoss().cuda(gpu)  
        if args.loss_type == "MSE": crit = torch.nn.MSELoss().cuda(gpu)
        if args.loss_type == "Fisher": crit = FisherMatrixLoss().cuda(gpu)

    # criterion used for the periodic validation: always single-view
    if args.loss_type == "Geodesic": val_crit = GeodesicLoss().cuda(gpu)
    if args.loss_type == "MSE": val_crit = torch.nn.MSELoss().cuda(gpu)
    if args.loss_type == "Fisher": val_crit = FisherMatrixLoss().cuda(gpu)

    optimizer = torch.optim.Adam(model.parameters(), args.lr)
    scaler = torch.amp.GradScaler("cuda")  # AMP: loss scaling for fp16 backward. This can save the training time

    if not args.snapshot == '':
        optimizer.load_state_dict(saved_state_dict['optimizer_state_dict'])

    #milestones = np.arange(num_epochs)
    milestones = [10, 20]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.5)

    print('Starting training.')
    min_loss = 9999
    global_iter = 0                       # accumulated optimisation steps over the whole run
    best_mae, best_iter, best_epoch, best_loss = float('inf'), -1, -1, float('nan')
    best_path = os.path.join(run_dir, 'best.pth')
    pascal_metric_str = 'easy'  # all or easy. We utilize the 'easy' (not 'all') to compare with other baselines

    for epoch in range(num_epochs):
        loss_sum = 0.0
        for i, (images, gt_mat, extra, _) in enumerate(train_loader):
            # pin_memory + non_blocking: overlap the host->device copy with compute
            images = images.cuda(gpu, non_blocking=True)

            # Pascal3D+ packs [class_idx, is_hard, 0] into the third slot
            class_idx = extra[:, 0].long().cuda(gpu, non_blocking=True) if is_pascal else None

            if args.K > 1:
                # images: (B, K, 3, H, W) -> run the backbone on all B*K views at once
                n_views = images.shape[1]
                flat = images.reshape(-1, *images.shape[2:])
            else:
                n_views, flat = 1, images

            # Forward pass in fp16
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                if class_idx is not None and args.emb_dim > 0:
                    # one class label per sample -> repeat it for the B*K views
                    pred_mat = model(flat, class_idx.repeat_interleave(n_views))
                else:
                    pred_mat = model(flat)

            if args.K > 1:
                # (B*K, ...) -> (B, K, ...) so the route-K loss can fuse the views
                pred_mat = pred_mat.reshape(-1, n_views, *pred_mat.shape[1:])

            # Calc loss in fp32: KL_Fisher takes an SVD on the CPU, which has no
            # Half kernel, and acos-based losses lose precision in fp16.
            loss = crit(gt_mat.cuda(gpu, non_blocking=True).float(), pred_mat.float())

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            global_iter += 1
            loss_sum += loss.item()

            if (i+1) % 50 == 0:
                formatted_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(formatted_time, 'Epoch [%d/%d], Iter [%d/%d] Loss: %.6f' % (epoch+1, num_epochs, i+1, len(train_loader), loss.item() ))

            # ---- periodic validation on the (external) evaluation set ----
            if val_loader is not None and global_iter % args.val_frequency == 0:
                if is_pascal:
                    v = evaluate_pascal(model, val_loader, val_crit, gpu, loss_type=args.loss_type,
                                        emb_dim=args.emb_dim, limit=args.val_limit,
                                        n_classes=args.n_classes)
                    
                    v_mae, v_loss = v[pascal_metric_str]['mean_median'], v['loss']
                    improved = v_mae == v_mae and v_mae < best_mae
                    if improved:
                        best_mae, best_iter, best_epoch, best_loss = v_mae, global_iter, epoch + 1, v_loss
                        torch.save({
                            'epoch': epoch,
                            'iter': global_iter,
                            'model_state_dict': model.state_dict(),
                            'val_loss': v_loss,
                            'val_mae': v_mae,          # mean median angle error (degrees)
                            'val_acc30': v[pascal_metric_str]['acc30'],
                            'val_acc15': v[pascal_metric_str]['acc15'],
                            'val_acc7_5': v[pascal_metric_str]['acc7_5'],
                        }, best_path)
                    formatted_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(formatted_time,
                          '[val @ iter %d] loss %.4f | All MeanMedian %.4f | Acc@30/15/7.5 %.4f/%.4f/%.4f | '
                          'Easy MeanMedian %.4f | Acc@30/15/7.5 %.4f/%.4f/%.4f %s'
                          % (global_iter, v_loss, v['all']['mean_median'], v['all']['acc30'],
                             v['all']['acc15'], v['all']['acc7_5'], v['easy']['mean_median'],
                             v['easy']['acc30'], v['easy']['acc15'], v['easy']['acc7_5'],
                             ' *best -> %s' % best_path if improved else
                             '(best %.4f @ iter %d)' % (best_mae, best_iter)))
                    continue

                v_loss, v_yaw, v_pitch, v_roll, v_mae = evaluate(model, val_loader, val_crit, gpu, args.loss_type,
                    is_dad=(args.val_dataset == 'DAD3DHeads'), limit=args.val_limit)
                improved = v_mae == v_mae and v_mae < best_mae     # NaN-safe
                if improved:
                    best_mae, best_iter, best_epoch, best_loss = v_mae, global_iter, epoch + 1, v_loss
                    torch.save({
                        'epoch': epoch,
                        'iter': global_iter,
                        'model_state_dict': model.state_dict(),
                        'val_loss': v_loss,
                        'val_mae': v_mae,
                    }, best_path)
                formatted_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(formatted_time, '[val @ iter %d] loss %.4f | Yaw %.4f, Pitch %.4f, Roll %.4f, MAE %.4f  %s'
                      % (global_iter, v_loss, v_yaw, v_pitch, v_roll, v_mae,
                         ' *best -> %s' % best_path if improved else '(best %.4f @ iter %d)' % (best_mae, best_iter)))
        
        avg_loss = loss_sum / (i+1)
        if min_loss > avg_loss:
            min_loss = avg_loss
        
        formatted_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(formatted_time, "Epoch: %d, avg_loss: %.4f, min_loss: %.4f"%(epoch+1, avg_loss, min_loss))
        if val_loader is not None:
            print('  best so far: {} {:.4f} (val loss {:.4f}) @ iter {} / epoch {}'.format(
                'MeanMedian' if is_pascal else 'MAE', best_mae, best_loss, best_iter, best_epoch))
        
        if b_scheduler:
            scheduler.step()

        '''
        # Save models at numbered epochs.
        if epoch % 1 == 0 and epoch < num_epochs:
            print('Taking snapshot last...')
            if epoch * 1.0 / num_epochs > 0.6:  # do not save ckpts too much times
                torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        # 'optimizer_state_dict': optimizer.state_dict(),  # remove this part to save space
                    }, run_dir + '/epoch_last.tar'
                )
            if min_loss == avg_loss:
                print('Taking snapshot best...')
                if epoch * 1.0 / num_epochs > 0.6:  # do not save ckpts too much times
                    torch.save({
                            'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            # 'optimizer_state_dict': optimizer.state_dict(),  # remove this part to save space
                        }, run_dir + '/epoch_best.tar'
                    )
        '''

    if val_loader is not None:
        print('Training finished. Best validation {} {:.4f} (val loss {:.4f}) at iter {} / epoch {}.'.format(
            'MeanMedian' if is_pascal else 'MAE', best_mae, best_loss, best_iter, best_epoch))
        print('Best weights: %s' % best_path)

        # "fixed last epoch" reference: a second, selection-free number. The best.pth
        # above is chosen on the test split (train_all=True, as in previous work), so
        # this line reports what the model achieves without that selection.
        if is_pascal:
            last = evaluate_pascal(model, val_loader, val_crit, gpu, loss_type=args.loss_type,
                                   emb_dim=args.emb_dim, limit=args.val_limit, n_classes=args.n_classes)
            print('  [last epoch] All MeanMedian {:.4f} | Acc@30/15/7.5 {:.4f}/{:.4f}/{:.4f} \n Easy MeanMedian {:.4f} | Acc@30/15/7.5 {:.4f}/{:.4f}/{:.4f}'.format(
                last['all']['mean_median'], last['all']['acc30'], last['all']['acc15'], last['all']['acc7_5'],
                last['easy']['mean_median'], last['easy']['acc30'], last['easy']['acc15'], last['easy']['acc7_5'] ))

    # ---- convert best.pth into a directly loadable inference model ----------
    # Equivalent to running:  python tools/convert_v2.py <best.pth> <best_deploy.pth> \
    #                             --network <net> --loss_type <loss>
    if os.path.exists(best_path) and not args.no_convert:
        try:
            convert_best(best_path, run_dir, args, gpu)
        except Exception as exc:
            print('[warn] conversion of best.pth failed ({}: {}). The raw checkpoint is still usable, '
                  'run tools/convert_v2.py manually if needed.'.format(type(exc).__name__, exc))
    elif not os.path.exists(best_path):
        print('No best.pth found (validation was disabled or never improved); nothing to convert.')
