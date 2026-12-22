# MaGA: Manifold Geometry Averaging for Robust SO(3) Rotation Estimation

PyTorch implementation of **MaGA** (**M**anifold **G**eometry **A**veraging), a consistency-training method for 3D rotation estimation. The repository covers: **(1) Head Pose Estimation (HPE)** on BIWI, 300W-LP&AFLW2000 and DAD-3DHeads (full-range head pose), and **(2) Object Orientation Estimation** on PASCAL3D+ (12 categories).

<p align="center"><img src="./assets/framework-overview.png" width=100% ></p>

<table>
  <tr>
    <td align="center" width=33%> Full-range HPE (DAD-3DHeads) </td>
    <td align="center" width=33%> Robust Front HPE (DAD-3DHeads) </td>
    <td align="center" width=33%> Occlusion-Aware HPE (DAD-3DHeads) </td>
  </tr>
  <tr>
    <td align="center" width=33%><img src="./assets/demo_full_20261217_133529.gif" width=96%></td>
    <td align="center" width=33%><img src="./assets/demo_full_20261217_133622.gif" width=96%></td>
    <td align="center" width=33%><img src="./assets/demo_full_20261222_141310.gif" width=96%></td>
  </tr>
</table>

## 1. Method at a Glance

For one image, K label-preserving augmented views are drawn (mild brightness / contrast / grayscale / cut-out).  Every view k gives a rotation R_k and the views are fused on SO(3) by projecting the Euclidean mean:

```
R̄  = Proj_SO3( (1/K) Σ_k R_k )        # SVD / orthogonal Procrustes
L  = d(R̄, R_gt) + λ · (1/K) Σ_k d(R_k, R̄) + β · (1/K) Σ_k d(R_k, R_gt)
```

where `d` is the rotation distance of the chosen loss type (geodesic distance, or a Fisher / Bingham matrix loss).  Defaults: `K=1` (single-view baseline), `λ=0.5` (compactness / view-agreement weight), `β=1.0` (per-view supervision weight; `β=0` recovers the original two-term objective).  With `--flip_equivariant` the second half of the views is horizontally mirrored by the dataset and un-mirrored in the loss (`R → S R S`, `S = diag(-1,1,1)`), turning the compactness term into an explicit flip-equivariance constraint.

## 2. Repository Layout

```
MaGA_slim/
├── train.py                 # training (Route-K consistency, Geodesic / Fisher / MSE)
├── test.py                  # evaluation (HPE euler MAE, DAD relative angle, Pascal metrics)
├── src/
│   ├── datasets.py          # BIWI, AFLW2000, 300W-LP, DAD-3DHeads (+ augmentation helpers)
│   ├── datasets_pascal.py   # PASCAL3D+ (two literature splits, class embedding)
│   ├── loss.py              # GeodesicLoss / FisherMatrixLoss (+ Route-K versions)
│   ├── metrics_pascal.py    # per-class median, Acc@30/15/7.5, easy subset
│   ├── model_v1.py, model_v2.py, model_v3.py   # backbones + heads
│   ├── func.py, utils.py, regressor.py
│   ├── fisher/              # Bingham / Fisher matrix utilities
│   ├── face_assets/         # 3D face mesh (vertices / triangles) + reference landmarks
│   └── Sim3DR/              # SemiUHPE's Sim3DR face renderer (Windows build + sources)
├── backbone/                # RepVGG-B1g2, TinyViT
├── BPJDet/                  # vendored BPJDet (body-head joint detector) for demo_full.py
├── tools/
│   ├── predict.py           # qualitative visualisation (3D face mesh / RGB axis arrows)
│   ├── demo.py              # real-time demo (RetinaFace), camera or --video, --save_vid
│   ├── demo_full.py         # real-time demo with BPJDet head detection (any head view)
│   ├── convert.py           # RepVGG re-parameterisation
│   ├── create_filename_list.py, prepare_pascal3d.py, zip_dad3dheads.py
│   └── models_*.json        # example multi-model lists for predict.py
├── datasets/                # put datasets here (not shipped)
├── weights/                 # put pretrained weights here (not shipped)
├── output/                  # training runs / predictions (not shipped)
└── requirements.txt
```

## 3. Installation

Tested with Python 3.13 and CUDA 13.2 (see `requirements.txt` for the exact versions. `pytorch3d` is only published as source on PyPI; install the prebuilt wheel that matches your torch / CUDA).

```bash
# 1. PyTorch with the CUDA build matching your driver, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
# 2. the remaining dependencies
pip install -r requirements.txt
```

Notes:

* `tools/predict.py` renders faces with the original **Sim3DR** renderer from [SemiUHPE](https://github.com/hnuzhy/SemiUHPE).  The compiled extension `src/Sim3DR/Sim3DR/Sim3DR_Cython.cp313-win_amd64.pyd` is included for Windows / CPython 3.13.  On other platforms or Python versions rebuild it with `src/Sim3DR/build_sim3dr.bat` (MSVC + Cython in `src/Sim3DR/pylib`).
* `tools/demo_full.py` needs the [BPJDet](https://huggingface.co/HoyerChou/BPJDet/tree/main) head-detector weights (see `ch_head_l_1536_e150_best_mMR.pt` in "Pretrained weights"). The vendored BPJDet code is made importable on modern setups by the compatibility shim in `demo_full.py` (no network access is needed); it does not touch the vendored files.
* `face-detection` (RetinaFace) is only needed by `tools/demo.py` and `tools/predict.py --detect`.

## 4. Datasets

Data are **not** included.  Obtain them from their official sources and arrange them as follows (paths are relative to the repository root):

| Dataset | Expected layout | Preparation |
|---|---|---|
| [BIWI](https://github.com/shamangary/FSA-Net#download-the-datasets) | `datasets/BIWI/BIWI_70_30_train.npz`, `BIWI_70_30_test.npz` (`image`, `pose` arrays) | FSA-Net release / your own preprocessing |
| [300W-LP](https://github.com/shamangary/FSA-Net#download-the-datasets) | `datasets/300W_LP/` + `files.txt` (122,380 lines) | `python tools/create_filename_list.py --root_dir datasets/300W_LP --thre 90 --filename files.txt` |
| [AFLW2000](https://github.com/shamangary/FSA-Net#download-the-datasets) | `datasets/AFLW2000/` (`.jpg` + `.mat`) + `files.txt` (1,964 lines) | same tool with `--root_dir datasets/AFLW2000 --thre 90 --filename files.txt` |
| [DAD-3DHeads](https://github.com/PinataFarms/DAD-3DHeads) | `datasets/DAD3DHeads/DAD3D_{train,val,test}.npz` (`image` paths, `pose` = `[yaw,pitch,roll]` degrees, `bbox` = `[x,y,w,h]`) | `python tools/zip_dad3dheads.py --root_dir datasets/DAD3DHeads/ --mode train` (and `val`, `test`) |
| [PASCAL3D+](https://cvgl.stanford.edu/projects/pascal3d.html) | `datasets/PASCAL3D/PASCAL3D+_release1.1/` (`Images/`, `Annotations/`) + `json_annotation/` | `python tools/prepare_pascal3d.py --data_dir datasets/PASCAL3D` |

## 5. Training

The run directory name encodes the configuration (backbone, dataset, batch size, epochs, loss, K / λ / β / feq, ...).  `best.pth` is selected by the periodic validation (`--val_frequency`) and, unless `--no_convert` is given, converted into a directly loadable inference model at the end of training.

```bash
# BIWI, Route-K (geodesic consistency), K=4
python train.py --dataset BIWI --data_dir datasets/BIWI \
  --filename_list datasets/BIWI/BIWI_70_30_train.npz \
  --val_dataset BIWI --val_data_dir datasets/BIWI \
  --val_filename_list datasets/BIWI/BIWI_70_30_test.npz \
  --val_batch_size 32 --val_frequency 500 --batch_size 32 --num_epochs 30 \
  --network dinov3s --K 4 --lam 0.5 --out_dir output/routeK

# 300W-LP -> AFLW2000, K=4 + flip-equivariance + per-view term
python train.py --dataset 300W_LP --data_dir datasets/300W_LP \
  --filename_list datasets/300W_LP/files.txt \
  --val_dataset AFLW2000 --val_data_dir datasets/AFLW2000 \
  -val_filename_list datasets/AFLW2000/files.txt \
  --val_batch_size 32 --val_frequency 500 --batch_size 32 --num_epochs 30 \
  --network dinov3b --K 4 --lam 0.5 --beta 1.0 --flip_equivariant --out_dir output/routeK

# DAD-3DHeads (full-range), K=4 + feq + beta
python train.py --dataset DAD3DHeads --data_dir datasets/DAD3DHeads \
  --filename_list datasets/DAD3DHeads/DAD3D_train.npz \
  --val_dataset DAD3DHeads --val_data_dir datasets/DAD3DHeads \
  --val_filename_list datasets/DAD3DHeads/DAD3D_test.npz \
  --val_batch_size 32 --val_frequency 500 --batch_size 32 --num_epochs 50 \
  --network dinov3b --K 4 --lam 0.5 --beta 1.0 --flip_equivariant --out_dir output/routeK

# PASCAL3D+ protocol A (ResNet-50, K=4 + feq)
python train.py --dataset Pascal3D --data_dir datasets/PASCAL3D \
  --val_dataset Pascal3D --val_data_dir datasets/PASCAL3D --val_batch_size 32 \
  --val_frequency 500 --batch_size 32 --num_epochs 300 --voc_train \
  --network resnet50 --K 4 --lam 0.5 --beta 1.0 --flip_equivariant --out_dir output/pascal
```

## 6. Evaluation

```bash
# Front HPE: prints [Total heads] Yaw/Pitch/Roll MAE
python test.py --dataset AFLW2000 --data_dir datasets/AFLW2000 \
  --filename_list datasets/AFLW2000/filesV2.txt --batch_size 32 \
  --snapshot output/.../best.pth --network dinov3b

# DAD-3DHeads: adds the full-range relative-angle / rotation-matrix metrics
python test.py --dataset DAD3DHeads --data_dir datasets/DAD3DHeads \
  --filename_list datasets/DAD3DHeads/DAD3D_test.npz --batch_size 32 \
  --snapshot output/.../best.pth --network dinov3b

# PASCAL3D+ (prints All and Easy mean-median + Acc@30/15/7.5)
python test.py --dataset Pascal3D --data_dir datasets/PASCAL3D --voc_train \
  --batch_size 32 --snapshot output/pascal/.../best.pth --network resnet50
```

Add `--voc_train` (and `--emb_dim 32 --n_classes 13` for class-embedding models) exactly as used at training time.  `--tta` averages the prediction with its horizontally mirrored view on SO(3). PASCAL3D+ metrics follow the object-orientation literature: per-class **median** angular error, averaged over the 12 classes, plus Acc@30 / Acc@15 / Acc@7.5; the "easy" subset is `is_hard < 0.5` (not occluded, not truncated, not difficult).

## 7. Visualisation and Demos

`tools/predict.py` renders one row per sample as `Input | GT | model 1 | model 2 ...` with full-resolution per-panel files (`<name>_Input.png`, `_GT.png`, `_<model>.png`). Faces (DAD / AFLW2000) are drawn with SemiUHPE's Sim3DR mesh; PASCAL3D+ samples get RGB axis arrows (X red, Y green, Z blue).  It can also rank samples by error (`--select hardest`), restrict to an error band (`--err_min/--err_max`), filter PASCAL classes (`--pascal_class`), and stack everything into one sheet (`--stack`).

```bash
# DAD / AFLW2000
python tools/predict.py --dad_split datasets/DAD3DHeads/DAD3D_test.npz --indices 0 \
  --models tools/models_dad.json --full_range --out_dir  output/viz/dad
python tools/predict.py --aflw_dir datasets/AFLW2000 --indices 0,12,33 \
  --models tools/models_aflw.json --out_dir  output/viz/aflw
# PASCAL3D+ hardest samples
python tools/predict.py --pascal_dir datasets/PASCAL3D --select hardest --topk 12 \
  --err_min 20 --stack --models tools/models_pascal.json --out_dir output/viz/pascal
```

Each entry of a `--models` json is `{"name": ..., "network": ..., "loss_type": ..., "snapshot": ...}` with optional `"emb_dim"`, `"n_classes"`, `"tta"`, `"class_idx"`.

Real-time demos (`tools/demo.py` with RetinaFace, `tools/demo_full.py` with BPJDet head detection for arbitrary head views) support the webcam (`--cam`) or a recorded video (`--video`), optional MP4 recording and output-size limiting:

```bash
python tools/demo_full.py --snapshot output/routeK/.../best.pth --network dinov3b \
  --full_range --cam 0 --save_vid
python tools/demo_full.py --snapshot output/routeK/.../best.pth --network dinov3b \
  --full_range --save_vid --video datasets/inputs/in.mp4 \
  --vid_path output/videos/out.mp4 --vid_max_side 720
```

`--save_vid` saves the annotated frames (H.264 via imageio/ffmpeg, OpenCV fallback), `--vid_fps` sets the video rate, `--vid_max_side` limits the saved long side (e.g. 720) while the on-screen display keeps the original resolution.

## 8. Pretrained Weights

Weights are not shipped with the repository. Please check our corresponding repo in [HuggingFace/MaGA](https://huggingface.co/HoyerChou/MaGA/tree/main)

* BPJDet head detector (for `tools/demo_full.py`): download `ch_head_l_1536_e150_best_mMR.pt` (see `BPJDet/weights/links.txt`) to `BPJDet/weights/`.
* MaGA checkpoints go anywhere and are referenced by `snapshot` in a `tools/models_*.json` file (or `--snapshot`).

The example `tools/models_*.json` files assume the checkpoints are under `output/`; edit the `snapshot` paths to match your layout.

## 9. Results (Reference Runs)

Single-seed results of the reference runs in the paper (see the paper for the full tables):

| Benchmark | Model | Metric | Value |
|---|---|---|---|
| BIWI (test 5,065) | DINOv3-B + MaGA (K=4, geodesic) | euler MAE | **2.23°** |
| AFLW2000 (test 1,964, 300W-LP trained) | DINOv3-B + MaGA (K=4, geodesic) | euler MAE | **3.12°** |
| DAD-3DHeads (test, full-range) | DINOv3-B + MaGA (K=4 + feq + β, 50 ep) | Geo. Dist. | **4.56°** |
| PASCAL3D+ (easy, n=8,793) | ResNet-50 + MaGA (K=4 + feq + β, 300 ep) | mean median | **7.74°** |

## 10. Acknowledgements

* [FSA-Net (CVPR'19)](https://github.com/shamangary/FSA-Net) — processed HPE datasets BIWI and 300W-LP&AFLW2000
* [6DRepNet (ICIP'22)](https://github.com/thohemp/6DRepNet) — the baseline and code base this project builds on
* [SemiUHPE (TPAMI'25)](https://github.com/hnuzhy/SemiUHPE) — 3D face renderer (the Sim3DR) and evaluation details
* [BPJDet (TPAMI'24)](https://github.com/HoyerChou/BPJDet) — body-head joint detection used by the full-range HPE demo
* [RetinaFace (CVPR'20)](https://github.com/serengil/retinaface) — human face detection used by the front-range HPE demo
* [pytorch3d](https://github.com/facebookresearch/pytorch3d) — rotation utilities

Datasets (BIWI, 300W-LP/AFLW2000, DAD-3DHeads, PASCAL3D+) and the third-party code above retain their own licenses; check them before redistribution.

## 11. Citation

If you find this code useful, please consider citing the paper (BibTeX will be added upon publication).

```
% MaGA (arxiv2026.12)
@article{zhou2026manifold,
  title={Manifold Geometry Averaging for Robust SO(3) Rotation Estimation},
  author={Zhou, Huayi and Han, Yiyang and Gao, Wei and Huang, Hui},
  journal={arXiv preprint arXiv:2609.34033},
  year={2026}
}
```

## 12. Contact

For questions or issues, please open an issue in this repository or send an e-mail to me zhouhuayi@szu.edu.cn.
