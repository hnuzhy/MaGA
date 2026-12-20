"""PASCAL3D+ dataset for the MaGA pipeline.

Design notes
------------
* The image preprocessing follows the original repo's ``Pascal3DSubsetCrop``
  (bbox crop clamped to the image, resize to 224); the projective *warp* of
  ``Pascal3DSubsetWarp`` is deliberately NOT ported -- all augmentation is done
  by the MaGA transform / K-view pipeline instead.
* The label is the object-to-camera rotation ``R`` (3x3), precomputed by
  ``tools/prepare_pascal3d.py`` from the camera model of the original repo.
  A horizontal image flip transforms it as ``R -> S R S`` with S=diag(-1,1,1).
* Two literature splits are reproduced verbatim (see ``_build_split``):
    ipdf_adj=False -> test = ImageNet-val    (Probabilistic Orientation / RPMG / Laplace)
    ipdf_adj=True  -> test = PASCAL-val      (Implicit-PDF / RotationNormFlow / Image2Sphere)
  ``train_all`` is hard-wired to True, exactly like the previous work: the
  training split is train+val and the periodic evaluation runs on the test split.
* ``__getitem__`` returns ``(img, R, [class_idx, is_hard, 0], filename)`` so the
  existing 4-tuple contract of the HPE datasets is preserved; ``returns_class_idx``
  tells train.py / test.py to route that third slot to the class embedding.
"""

import os
import json

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.datasets import _augment_view, _mild_cutout

DATASET_FOLDER_NAME = 'PASCAL3D+_release1.1'
JSON_ANNOTATION_FOLDER = 'json_annotation'

PASCAL_CLASSES = ['aeroplane', 'bicycle', 'boat', 'bottle', 'bus', 'car',
                  'chair', 'diningtable', 'motorbike', 'sofa', 'train', 'tvmonitor']

_FLIP = Image.FLIP_LEFT_RIGHT
_S = np.diag([-1.0, 1.0, 1.0])


def resolve_release_dir(data_dir):
    cand = os.path.join(data_dir, DATASET_FOLDER_NAME)
    if os.path.isdir(os.path.join(cand, 'Images')):
        return cand
    if os.path.isdir(os.path.join(data_dir, 'Images')):
        return data_dir
    raise FileNotFoundError(
        'could not find the PASCAL3D+ release under "{}" (expected {}/{} or {}/Images)'.format(
            data_dir, data_dir, DATASET_FOLDER_NAME, data_dir))


def _read_lines(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f if line.strip()]


class Pascal3DPlus(Dataset):
    # tells train.py / test.py that slot 3 carries [class_idx, is_hard, 0]
    returns_class_idx = True

    def __init__(self, data_dir, filename_list=None, transform=None, train_mode=True,
                 K=1, flip_views=False, ipdf_adj=False, voc_train=False, image_size=224,
                 json_dir=None, ad_base=0.1):
        self.transform = transform
        self.train_mode = bool(train_mode)
        self.K = int(K)
        self.flip_views = bool(flip_views)
        self.ipdf_adj = bool(ipdf_adj)     # False: test = ImageNet-val, True: test = PASCAL-val
        self.voc_train = bool(voc_train)   # add the extra PASCAL (or ImageNet-test) images to train
        self.image_size = int(image_size)
        self.ad_base = float(ad_base)      # bbox margin base, as in Pose_DAD3DHeads

        self.release = resolve_release_dir(data_dir)
        self.image_root = os.path.join(self.release, 'Images')
        # the json folder can live elsewhere (34k small files): explicit argument,
        # then $PASCAL3D_JSON_DIR, then the default location inside the release
        self.json_root = (json_dir or os.environ.get('PASCAL3D_JSON_DIR')
                          or os.path.join(self.release, JSON_ANNOTATION_FOLDER))

        if not os.path.isdir(self.json_root) or not any(
                f.endswith('.json') for f in os.listdir(self.json_root)):
            raise FileNotFoundError(
                'json annotations not found in "{}".\n'
                'Run this first:  python tools/prepare_pascal3d.py --data_dir {}'.format(
                    self.json_root, data_dir))

        # sort numerically so that samples[i] is exactly i.json (the original repo
        # indexes the annotations by integer id); a lexicographic sort would put
        # "10.json" right after "1.json"
        names = [f for f in os.listdir(self.json_root) if f.endswith('.json')]
        names.sort(key=lambda f: int(os.path.splitext(f)[0]))
        self.samples = []
        for name in names:
            with open(os.path.join(self.json_root, name), 'r') as f:
                self.samples.append(json.load(f))

        # filename -> [sample indices] (an image may contain several objects).
        # paths are normalised to forward slashes so that the split lists match
        # regardless of how the json files were generated (Windows/Linux).
        self._by_filename = {}
        for i, s in enumerate(self.samples):
            self._by_filename.setdefault(s['filename'].replace('\\', '/'), []).append(i)

        train_idx, val_idx, test_idx = self._build_split()
        self.train_idx, self.val_idx, self.test_idx = train_idx, val_idx, test_idx
        # train_all=True (literature convention): train on train+val, evaluate on test
        self.indices = list(train_idx) + list(val_idx) if self.train_mode else list(test_idx)

        split = 'train(train+val)' if self.train_mode else 'test'
        print("dataset samples: {} | views per sample: {} | Pascal3D+ {} split, ipdf_adj={}, voc_train={} "
              "-> {} instances".format(len(self.samples), self.K, split, self.ipdf_adj, self.voc_train,
                                       len(self.indices)))
        print("  split sizes: train {}, val {}, test {}".format(
            len(train_idx), len(val_idx), len(test_idx)))

    # ------------------------------------------------------------------ splits
    def _imagenet_list(self, split):
        """{class}_imagenet_{split}.txt  ->  ['{class}_imagenet/{name}.JPEG', ...]"""
        out = []
        for cls in PASCAL_CLASSES:
            path = os.path.join(self.release, 'Image_sets', '{}_imagenet_{}.txt'.format(cls, split))
            for name in _read_lines(path):
                out.append('{}/{}'.format(cls + '_imagenet', name + '.JPEG'))
        return out

    def _pascal_voc_list(self, split):
        """VOCdevkit ImageSets/Main/{class}_{split}.txt (second column == '1')."""
        out = []
        base = os.path.join(self.release, 'PASCAL', 'VOCdevkit', 'VOC2012', 'ImageSets', 'Main')
        for cls in PASCAL_CLASSES:
            path = os.path.join(base, '{}_{}.txt'.format(cls, split))
            for line in _read_lines(path):
                parts = line.split()
                if len(parts) >= 2 and parts[1] == '1':
                    out.append('{}/{}'.format(cls + '_pascal', parts[0] + '.jpg'))
        return out

    def _all_pascal_images(self):
        """Every image under Images/*pascal* (used by the non-adjusted split)."""
        out = []
        for d in sorted(os.listdir(self.image_root)):
            if 'pascal' in d.lower() and os.path.isdir(os.path.join(self.image_root, d)):
                for fname in sorted(os.listdir(os.path.join(self.image_root, d))):
                    out.append('{}/{}'.format(d, fname))
        return out

    def _to_indices(self, filenames):
        idx = []
        missing = 0
        for name in filenames:
            hit = self._by_filename.get(name)
            if hit:
                idx.extend(hit)
            else:
                missing += 1
        return idx, missing

    def _build_split(self):
        # the strided validation subset of the original repo: arange(N*0.3)/0.3
        def strided_val(items, frac=0.3):
            items = sorted(items)
            sel = (np.arange(len(items) * frac) / frac).astype(int)
            sel = np.clip(sel, 0, len(items) - 1)
            val = [items[i] for i in sel]
            train = sorted(set(items) - set(val))
            return train, val

        imagenet_train, imagenet_val = strided_val(self._imagenet_list('train'))

        if not self.ipdf_adj:
            # --- (NIPS2020 / RPMG / Laplace): ImageNet-val is the test set
            train_split = list(imagenet_train)
            val_split = list(imagenet_val)
            test_split = self._imagenet_list('val')
            if self.voc_train:
                train_split = train_split + self._all_pascal_images()
        else:
            # --- (ICML2021 Implicit-PDF): PASCAL-val is the test set
            pascal_train = self._pascal_voc_list('train')
            pascal_test = self._pascal_voc_list('val')
            if self.voc_train:
                train_split = imagenet_train + pascal_train + self._imagenet_list('val')
            else:
                train_split = imagenet_train + pascal_train
            val_split = imagenet_val
            test_split = pascal_test

        train_idx, m1 = self._to_indices(train_split)
        val_idx, m2 = self._to_indices(val_split)
        test_idx, m3 = self._to_indices(test_split)
        if m1 + m2 + m3:
            print('  [warn] {} split entries had no matching json annotation'.format(m1 + m2 + m3))

        # the original repo aborts if the splits intersect
        s_tr, s_va, s_te = set(train_idx), set(val_idx), set(test_idx)
        if s_tr & s_va or s_tr & s_te or s_va & s_te:
            raise RuntimeError('train/val/test split intersection detected')
        return train_idx, val_idx, test_idx

    # ------------------------------------------------------------- item access
    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        s = self.samples[self.indices[index]]

        img = Image.open(os.path.join(self.image_root, s['filename'])).convert('RGB')
        W, H = img.size
        b = s['bbox']
        bw, bh = max(float(b[2]) - float(b[0]), 1.0), max(float(b[3]) - float(b[1]), 1.0)
        cx, cy = float(b[0]) + bw / 2.0, float(b[1]) + bh / 2.0
        # square side estimate exactly as in Pose_DAD3DHeads
        pad_len = (bw + bh) / 2.0

        def crop_face(image):
            """Square crop with a random margin, black-padded when it hits the border.

            Mirrors ``Pose_DAD3DHeads.__getitem__``: the margin ``ad`` is drawn
            uniformly in [ad_base, ad_base + 0.1] during training (so the crop
            scale varies from sample to sample) and fixed at ad_base + 0.05 at
            evaluation time. PASCAL3D+ boxes are tight, so the extra margin also
            guarantees the whole object is visible.
            """
            if self.train_mode:
                ad = np.random.random_sample() * 0.1 + self.ad_base
            else:
                ad = 0.05 + self.ad_base

            half = (0.5 + ad) * pad_len
            nx_min = max(int(cx - half), 0)
            nx_max = min(int(cx + half), W - 1)
            ny_min = max(int(cy - half), 0)
            ny_max = min(int(cy + half), H - 1)
            if nx_max <= nx_min + 1 or ny_max <= ny_min + 1:
                # degenerate box: use the whole image
                nx_min, ny_min, nx_max, ny_max = 0, 0, W - 1, H - 1

            # clamping to the image may have made the box non-square -> pad the
            # short side with black so the network always sees a square crop
            left, top, right, bottom = nx_min, ny_min, nx_max, ny_max
            temph, tempw = bottom - top, right - left
            if temph > tempw:
                pad_top = pad_bottom = 0
                pad_left = pad_right = int((temph - tempw) / 2)
            else:
                pad_top = pad_bottom = int((tempw - temph) / 2)
                pad_left = pad_right = 0

            nx_min = max(left - pad_left, 0)
            ny_min = max(top - pad_top, 0)
            nx_max = min(right + pad_right, W - 1)
            ny_max = min(bottom + pad_bottom, H - 1)

            crop = image.crop((nx_min, ny_min, nx_max, ny_max))
            cw, ch = crop.size
            # guarantee an exact square canvas: when the box did not touch the
            # border cw == ch and nothing is padded; when it did, the clipped side
            # gets black bars (the object stays centred)
            side = max(cw, ch)
            canvas = Image.new(crop.mode, (side, side), (0, 0, 0))
            canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2))
            return canvas.resize((self.image_size, self.image_size), Image.BILINEAR)

        img = crop_face(img)

        R = torch.tensor(s['R'], dtype=torch.float32).view(3, 3)

        if self.train_mode:
            # horizontal flip: the mirrored image shows the mirrored pose, R -> S R S
            if np.random.random_sample() < 0.5:
                R = torch.from_numpy(_S @ R.numpy() @ _S).float()
                img = img.transpose(_FLIP)

        if self.transform is not None:
            if self.train_mode and self.K > 1:
                views = []
                for k in range(self.K):
                    v = _augment_view(img)
                    # fixed flip composition for --flip_equivariant (loss un-mirrors with S R S)
                    if self.flip_views and k >= self.K // 2:
                        v = v.transpose(_FLIP)
                    views.append(_mild_cutout(self.transform(v)))
                img = torch.stack(views, 0)                 # (K, 3, H, W)
            else:
                img = self.transform(img)

        extra = torch.tensor([float(s['class']), float(s['is_hard']), 0.0])
        return img, R, extra, s['filename']
