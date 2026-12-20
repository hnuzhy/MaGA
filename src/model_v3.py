"""PASCAL3D+ model variants: backbone + optional class embedding.

Four classes, two interfaces:

    SixDRepNetResNet       torchvision ResNet, no class conditioning
    SixDRepNetResNetPlus   torchvision ResNet + class embedding
    SixDRepNetDINO         DINOv2 / DINOv3 ViT, no class conditioning
    SixDRepNetDINOPlus     DINOv2 / DINOv3 ViT + class embedding

The plain classes mirror ``SixDRepNetDINO`` in src/model_v1.py; the ``Plus``
classes consume ``[pooled_feature, class_embedding]`` in the regression head
instead of the pooled feature alone. PASCAL3D+ contains 12 object categories
whose shape statistics differ a lot, so conditioning on the category helps (this
mirrors the ``ResnetHead`` design of the previous RobustRotReg code base).

    model(x)                     # plain classes, and Plus with emb_dim == 0
    model(x, class_idx)          # Plus with emb_dim > 0

``SixDRepNetResNetPlus`` with ``emb_dim=0`` is exactly equivalent to
``SixDRepNetResNet``, so a single class covers the "class-unknown object
rotation" ablation as well.

The original model file is left untouched so that existing MaGA results stay
reproducible.
"""

import os

import torch
import torch.nn as nn
import timm
from torchvision import models  # for the ResNet models

from src import utils


# --------------------------------------------------------------------------- #
# pretrained backbones
# --------------------------------------------------------------------------- #
# ResNet-50 trained with MoCo v2 for 800 epochs. Keys are named exactly like
# torchvision's resnet50 (conv1.*, bn1.*, layer1..4.*); only the "fc.*" entries
# differ -- the contrastive projection head fc.0/fc.2 -- and those are dropped
# because our regression head replaces fc.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOCOV2_R50 = os.path.join(_REPO_ROOT, 'weights', 'official', 'res50_moco_v2_800ep_pretrain.pth')


def _load_checkpoint(path):
    """torch.load that also accepts checkpoints holding non-tensor objects."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _normalise_state(state):
    """Unwrap the common checkpoint envelopes and normalise MoCo key prefixes."""
    if isinstance(state, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    out = {}
    for k, v in state.items():
        if 'encoder_k' in k:            # MoCo momentum encoder, unused
            continue
        if 'encoder_q' in k:            # MoCo online encoder -> plain parameter name
            k = k.split('encoder_q.')[-1]
        if k.startswith('module.'):
            k = k[len('module.'):]
        out[k] = v
    return out


############################################################################################################

# Downloading checkpoints into C:\Users\admin/.cache\torch\hub\checkpoints\
class SixDRepNetResNetPlus(nn.Module):
    """ResNet backbone (torchvision) with an optional class embedding.

    Same interface as ``SixDRepNetDINOPlus`` below, so it can be used as a
    drop-in replacement for the PASCAL3D+ experiments:

        model(x)                     # emb_dim == 0
        model(x, class_idx)          # emb_dim > 0

    ``out_dim`` is the width of the pooled feature, which is exactly
    ``in_features`` of the original ``fc`` layer (i.e. 512 * block.expansion):

        R18 / R34                          ->  512
        R50 / R101 / R152                  -> 2048
    """

    # model_name -> (torchvision builder, out_dim of the pooled feature)
    VARIANTS = {
        "R18":   ("resnet18",            512),   # resnet18         -> out_dim 512
        "R34":   ("resnet34",            512),   # resnet34         -> out_dim 512
        "R50":   ("resnet50",           2048),   # resnet50         -> out_dim 2048
        "R101":  ("resnet101",          2048),   # resnet101        -> out_dim 2048
        "R152":  ("resnet152",          2048),   # resnet152        -> out_dim 2048
        "W50":   ("wide_resnet50_2",    2048),   # wide_resnet50_2  -> out_dim 2048
        "W101":  ("wide_resnet101_2",   2048),   # wide_resnet101_2 -> out_dim 2048
        "X50":   ("resnext50_32x4d",    2048),   # resnext50_32x4d  -> out_dim 2048
        "X101":  ("resnext101_32x8d",   2048),   # resnext101_32x8d -> out_dim 2048
    }

    def __init__(self, pretrained=True, gpu_id=0, model_name="R50", loss_type="Geodesic",
                 n_classes=13, emb_dim=32, mocov2=False):
        super(SixDRepNetResNetPlus, self).__init__()
        self.gpu_id = gpu_id
        self.loss_type = loss_type
        self.model_name = model_name
        self.emb_dim = int(emb_dim)
        self.n_classes = int(n_classes)
        self.mocov2 = bool(mocov2)

        key = str(model_name).upper()
        if key not in self.VARIANTS:
            key = next((k for k, (name, _) in self.VARIANTS.items()
                        if name == str(model_name).lower()), key)
        if key not in self.VARIANTS:
            raise NameError('unknown ResNet variant: {} (available: {})'.format(
                model_name, ', '.join(self.VARIANTS)))
        builder_name, out_dim = self.VARIANTS[key]
        self.fea_dim = out_dim

        if self.mocov2 and key != "R50":
            raise ValueError('--mocov2 provides ResNet-50 weights only, but model_name is {}'.format(key))

        # priority: explicit path > MoCo v2 (--mocov2) > torchvision DEFAULT > random
        local_ckpt = pretrained if isinstance(pretrained, str) else None
        if local_ckpt is None and self.mocov2:
            local_ckpt = MOCOV2_R50
            if not os.path.isfile(local_ckpt):
                raise FileNotFoundError(
                    'MoCo v2 weights not found: {} (expected under weights/official/)'.format(local_ckpt))
        if local_ckpt is not None and not os.path.isfile(local_ckpt):
            raise FileNotFoundError("ResNet checkpoint not found: {}".format(local_ckpt))
        weights = 'DEFAULT' if (bool(pretrained) and local_ckpt is None) else None

        builder = getattr(models, builder_name)
        try:
            model = builder(weights=weights, progress=False)
        except TypeError:                      # torchvision < 0.13
            model = builder(pretrained=weights is not None, progress=False)

        if local_ckpt is not None:
            state = _normalise_state(_load_checkpoint(local_ckpt))
            # checkpoints written by this class are keyed "model_net.*"
            if any(k.startswith("model_net.") for k in state):
                state = {k[len("model_net."):]: v for k, v in state.items()}
            state = {k: v for k, v in state.items() if not k.startswith("fc.")}
            res = model.load_state_dict(state, strict=False)
            loaded = len(state) - len(res.unexpected_keys)
            print("[SixDRepNetResNet{}] backbone weights: {} -> {} tensors loaded "
                  "(missing {}, unexpected {})".format(
                      'Plus' if self.emb_dim > 0 else '',
                      'MoCo v2' if self.mocov2 else os.path.basename(local_ckpt),
                      loaded, len(res.missing_keys), len(res.unexpected_keys)))
        elif weights == 'DEFAULT':
            print("[SixDRepNetResNet{}] backbone weights: torchvision DEFAULT".format(
                'Plus' if self.emb_dim > 0 else ''))

        if loss_type == "Geodesic" or loss_type == "MSE":
            cls_dim = 6
        if loss_type == "Fisher":
            cls_dim = 9  # a 3 x 3 fisherMatrix

        if self.emb_dim > 0:
            # index 0 is unused: PASCAL3D+ classes are 1..12
            self.class_embedding = nn.Embedding(self.n_classes, self.emb_dim)
            nn.init.normal_(self.class_embedding.weight, 0, 0.01)
            head_in = out_dim + self.emb_dim
        else:
            self.class_embedding = None
            head_in = out_dim

        # torchvision's ResNet calls self.fc at the end of forward(); replacing
        # fc (NOT a new "classifier" attribute, which would be dead code and
        # leave the 1000-class fc in place) makes model(x) return cls_dim values.
        model.fc = nn.Linear(head_in, cls_dim)
        nn.init.normal_(model.fc.weight, 0, 0.01)
        nn.init.zeros_(model.fc.bias)
        self.model_net = model

    # ------------------------------------------------------------------ forward
    def forward_features(self, x):
        """Pooled backbone feature (B, fea_dim), i.e. before the regression head."""
        m = self.model_net
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.relu(x)
        x = m.maxpool(x)
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)
        return torch.flatten(m.avgpool(x), 1)

    def forward(self, x, class_idx=None):
        feat = self.forward_features(x)
        if self.class_embedding is not None:
            if class_idx is None:
                raise ValueError("SixDRepNetResNetPlus with emb_dim>0 needs class_idx")
            feat = torch.cat([feat, self.class_embedding(class_idx.long())], dim=1)
        out = self.model_net.fc(feat)

        if self.gpu_id == -1:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(out, False, self.gpu_id)
            if self.loss_type == "Fisher":
                return out  # a 3 x 3 fisherMatrix
        else:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(out, True, self.gpu_id)
            if self.loss_type == "Fisher":
                return out  # a 3 x 3 fisherMatrix


############################################################################################################


class SixDRepNetResNet(SixDRepNetResNetPlus):
    """ResNet backbone WITHOUT class conditioning (the plain rotation regressor).

    This is the counterpart of ``SixDRepNetDINO`` in src/model_v1.py: use it when
    the object category is unknown, i.e. the ``--emb_dim 0`` ablation.

        model = SixDRepNetResNet(pretrained=True, gpu_id=0, model_name="R50")
        R = model(x)                       # (B, 3, 3)

    It is implemented as ``SixDRepNetResNetPlus`` with ``emb_dim=0`` rather than a
    second copy of the backbone code, so the two stay in sync; the parameter names
    are identical to a ``SixDRepNetResNetPlus`` built with ``emb_dim=0``, which
    means such a checkpoint loads here directly (and vice versa).
    """

    def __init__(self, pretrained=True, gpu_id=0, model_name="R50", loss_type="Geodesic",
                 mocov2=False):
        super(SixDRepNetResNet, self).__init__(pretrained=pretrained, gpu_id=gpu_id,
                                               model_name=model_name, loss_type=loss_type,
                                               n_classes=13, emb_dim=0, mocov2=mocov2)

    def forward(self, x):
        return super(SixDRepNetResNet, self).forward(x, None)


############################################################################################################


class SixDRepNetDINOPlus(nn.Module):
    VARIANTS = {
        # --- DINOv2, patch 14
        "vits14": "vit_small_patch14_dinov2.lvd142m",
        "vitb14": "vit_base_patch14_dinov2.lvd142m",
        "vitl14": "vit_large_patch14_dinov2.lvd142m",
        # --- DINOv3, patch 16
        "vits16": "vit_small_patch16_dinov3.lvd1689m",
        "vitb16": "vit_base_patch16_dinov3.lvd1689m",
        "vitl16": "vit_large_patch16_dinov3.lvd1689m",
        "vits16plus": "vit_small_plus_patch16_dinov3.lvd1689m",
    }

    def __init__(self,
                 model_name="vits16",
                 pretrained=True,
                 gpu_id=0,
                 loss_type="Geodesic",
                 n_classes=13,
                 emb_dim=32,
                 img_size=224):
        super(SixDRepNetDINOPlus, self).__init__()
        self.gpu_id = gpu_id
        self.loss_type = loss_type
        self.model_name = model_name
        self.emb_dim = int(emb_dim)
        self.n_classes = int(n_classes)

        timm_name = self.VARIANTS.get(str(model_name).lower(), model_name)
        local_ckpt = pretrained if isinstance(pretrained, str) else None
        if local_ckpt is not None and not os.path.isfile(local_ckpt):
            raise FileNotFoundError("DINO checkpoint not found: {}".format(local_ckpt))

        use_hub_weights = bool(pretrained) and local_ckpt is None
        try:
            model = timm.create_model(timm_name, pretrained=use_hub_weights, num_classes=0,
                                      img_size=img_size, dynamic_img_size=True)
        except TypeError:
            model = timm.create_model(timm_name, pretrained=use_hub_weights, num_classes=0,
                                      img_size=img_size)

        if local_ckpt is not None:
            state = torch.load(local_ckpt, map_location="cpu")
            if isinstance(state, dict):
                for key in ("model", "model_state_dict", "state_dict"):
                    if key in state and isinstance(state[key], dict):
                        state = state[key]
                        break
            if any(k.startswith("model_net.") for k in state):
                state = {k[len("model_net."):]: v for k, v in state.items()}
            state = {k: v for k, v in state.items() if not k.startswith("head.")}
            model.load_state_dict(state, strict=False)

        out_dim = getattr(model, "num_features", None) or model.embed_dim
        self.fea_dim = out_dim

        if loss_type == "Geodesic" or loss_type == "MSE":
            cls_dim = 6
        if loss_type == "Fisher":
            cls_dim = 9

        if self.emb_dim > 0:
            # index 0 is unused: PASCAL3D+ classes are 1..12
            self.class_embedding = nn.Embedding(self.n_classes, self.emb_dim)
            nn.init.normal_(self.class_embedding.weight, 0, 0.01)
            head_in = out_dim + self.emb_dim
        else:
            self.class_embedding = None
            head_in = out_dim

        model.head = nn.Linear(head_in, cls_dim)
        nn.init.normal_(model.head.weight, 0, 0.01)
        nn.init.zeros_(model.head.bias)
        self.model_net = model

    # ------------------------------------------------------------------ forward
    def forward_features(self, x):
        """Pooled backbone feature (B, fea_dim), i.e. before the regression head."""
        feats = self.model_net.forward_features(x)
        return self.model_net.forward_head(feats, pre_logits=True)

    def forward(self, x, class_idx=None):
        feat = self.forward_features(x)
        if self.class_embedding is not None:
            if class_idx is None:
                raise ValueError("SixDRepNetDINOPlus with emb_dim>0 needs class_idx")
            feat = torch.cat([feat, self.class_embedding(class_idx.long())], dim=1)
        out = self.model_net.head(feat)

        if self.gpu_id == -1:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(out, False, self.gpu_id)
            if self.loss_type == "Fisher":
                return out
        else:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(out, True, self.gpu_id)
            if self.loss_type == "Fisher":
                return out
