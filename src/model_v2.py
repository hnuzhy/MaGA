import math
import os
import torch
from torch import nn
from src import utils
from backbone.repvgg import get_RepVGG_func_by_name
from backbone.tiny_vit import tiny_vit_11m_224, tiny_vit_21m_224 # for tinyViT
from torchvision import models  # for the EfficientNetV2 models
import timm  # for the DINOv2 / DINOv3 backbones

class SixDRepNet(nn.Module):
    def __init__(self,
                 backbone_name, backbone_file, deploy,
                 bins=(1, 2, 3, 6),
                 droBatchNorm=nn.BatchNorm2d,
                 pretrained=True, 
                 gpu_id=0,
                 loss_type="Geodesic"):
        super(SixDRepNet, self).__init__()
        self.gpu_id = gpu_id
        repvgg_fn = get_RepVGG_func_by_name(backbone_name)
        backbone = repvgg_fn(deploy)
        if pretrained:
            checkpoint = torch.load(backbone_file)
            if 'state_dict' in checkpoint:
                checkpoint = checkpoint['state_dict']
            ckpt = {k.replace('module.', ''): v for k,
                    v in checkpoint.items()}  # strip the names
            backbone.load_state_dict(ckpt)

        self.layer0, self.layer1, self.layer2, self.layer3, self.layer4 = backbone.stage0, backbone.stage1, backbone.stage2, backbone.stage3, backbone.stage4
        self.gap = nn.AdaptiveAvgPool2d(output_size=1)

        last_channel = 0
        for n, m in self.layer4.named_modules():
            if ('rbr_dense' in n or 'rbr_reparam' in n) and isinstance(m, nn.Conv2d):
                last_channel = m.out_channels

        fea_dim = last_channel  # 2048

        if loss_type == "Geodesic" or loss_type == "MSE": cls_dim = 6
        if loss_type == "Fisher": cls_dim = 9  # a 3 x 3 fisherMatrix

        # self.linear_reg = nn.Linear(fea_dim, cls_dim)
        self.loss_type = loss_type

        self.linear_reg = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(fea_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU6(inplace=True),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU6(inplace=True),
            nn.Linear(128, cls_dim),
        )

        for m in self.linear_reg :
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):

        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x= self.gap(x)
        x = torch.flatten(x, 1)
        x = self.linear_reg(x)
        if self.gpu_id ==-1:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(x, False, self.gpu_id)
            if self.loss_type == "Fisher":
                return x  # a 3 x 3 fisherMatrix
        else:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(x, True, self.gpu_id)
            if self.loss_type == "Fisher":
                return x  # a 3 x 3 fisherMatrix


class SixDRepNet2(nn.Module):  # the ResNet Version/Backbone (not used in this repo)
    def __init__(self, block, layers, fc_layers=1):
        self.inplanes = 64
        super(SixDRepNet2, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AvgPool2d(7)

        self.linear_reg = nn.Linear(512*block.expansion,6)

        # Vestigial layer from previous experiments
        self.fc_finetune = nn.Linear(512 * block.expansion + 3, 3)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)

        x = self.linear_reg(x)        
        out = utils.compute_rotation_matrix_from_ortho6d(x)

        return out


############################################################################################################

# Downloading: "https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth" to C:\Users\admin/.cache\torch\hub\checkpoints\efficientnet_v2_s-dd5fe13b.pth
# Downloading: "https://download.pytorch.org/models/efficientnet_v2_m-dc08266a.pth" to C:\Users\admin/.cache\torch\hub\checkpoints\efficientnet_v2_m-dc08266a.pth
class SixDRepNetEffNetV2(nn.Module):
    def __init__(self, pretrained=True, gpu_id=0, model_name="S", loss_type="Geodesic"):
        super(SixDRepNetEffNetV2, self).__init__()
        if model_name == "S": model = models.efficientnet_v2_s(weights='DEFAULT')  # smaller yet better MAE performance
        if model_name == "M": model = models.efficientnet_v2_m(weights='DEFAULT')  # similar parameters with RepVGG-B1g2
        if model_name == "L": model = models.efficientnet_v2_l(weights='DEFAULT')
        out_dim = 1280
        if loss_type == "Geodesic" or loss_type == "MSE": cls_dim = 6
        if loss_type == "Fisher": cls_dim = 9  # a 3 x 3 fisherMatrix
        # model.classifier = nn.Linear(out_dim, cls_dim)
        # self.model_net = model
        self.gpu_id = gpu_id
        self.loss_type = loss_type

        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(out_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU6(inplace=True),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU6(inplace=True),
            nn.Linear(128, cls_dim),
        )
        
        for m in model.classifier:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

        self.model_net = model

    def forward(self, x):
        x = self.model_net(x)
        if self.gpu_id ==-1:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(x, False, self.gpu_id)
            if self.loss_type == "Fisher":
                return x  # a 3 x 3 fisherMatrix
        else:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(x, True, self.gpu_id)
            if self.loss_type == "Fisher":
                return x  # a 3 x 3 fisherMatrix

# Downloading: "https://github.com/wkcn/TinyViT-model-zoo/releases/download/checkpoints/tiny_vit_21m_22kto1k_distill.pth" to C:\Users\admin/.cache\torch\hub\checkpoints\tiny_vit_21m_22kto1k_distill.pth
class SixDRepNetTinyViT(nn.Module):
    def __init__(self, pretrained=True, gpu_id=0, loss_type="Geodesic"):
        super(SixDRepNetTinyViT, self).__init__()
        # model = tiny_vit_11m_224(pretrained=pretrain)
        # out_dim = 448
        model = tiny_vit_21m_224(pretrained=pretrained)  # similar parameters with RepVGG-B1g2
        out_dim = 576
        if loss_type == "Geodesic" or loss_type == "MSE": cls_dim = 6
        if loss_type == "Fisher": cls_dim = 9  # a 3 x 3 fisherMatrix
        # model.classifier = nn.Linear(out_dim, cls_dim)
        # self.model_net = model
        self.gpu_id = gpu_id
        self.loss_type = loss_type

        model.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(out_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU6(inplace=True),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU6(inplace=True),
            nn.Linear(64, cls_dim),
        )
        
        for m in model.head:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

        self.model_net = model

    def forward(self, x):
        x = self.model_net(x)
        if self.gpu_id ==-1:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(x, False, self.gpu_id)
            if self.loss_type == "Fisher":
                return x  # a 3 x 3 fisherMatrix
        else:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(x, True, self.gpu_id)
            if self.loss_type == "Fisher":
                return x  # a 3 x 3 fisherMatrix


############################################################################################################

# DINOv2 / DINOv3 ViT backbones, loaded through timm (already a dependency of
# backbone/tiny_vit.py), so no extra package is required.
#
# The pretrained weights live on the HuggingFace Hub. If huggingface.co is not
# reachable from your network, either export a mirror endpoint before training
#
#     $env:HF_ENDPOINT='https://hf-mirror.com'        # PowerShell
#     export HF_ENDPOINT=https://hf-mirror.com        # bash
#
# or pass a local checkpoint path as ``pretrained`` (mirroring how
# ``SixDRepNet`` takes ``backbone_file``).
#
# Aliases below map to the timm model names; ``num_features`` is read from the
# model itself, so DINOv2-S/B/L (384/768/1024) and DINOv3-S/B/L all work.
#   DINOv2        : patch 14, trained at 518 (we run at 224)
#   DINOv3        : patch 16, trained at 256 / 1689M images
class SixDRepNetDINO(nn.Module):
    VARIANTS = {
        # --- DINOv2, patch 14
        "vits14": "vit_small_patch14_dinov2.lvd142m",
        "vitb14": "vit_base_patch14_dinov2.lvd142m",
        "vitl14": "vit_large_patch14_dinov2.lvd142m",
        "vits14reg": "vit_small_patch14_reg4_dinov2.lvd142m",
        "vitb14reg": "vit_base_patch14_reg4_dinov2.lvd142m",
        "vitl14reg": "vit_large_patch14_reg4_dinov2.lvd142m",
        # --- DINOv3, patch 16
        "vits16": "vit_small_patch16_dinov3.lvd1689m",
        "vitb16": "vit_base_patch16_dinov3.lvd1689m",
        "vitl16": "vit_large_patch16_dinov3.lvd1689m",
        "vits16plus": "vit_small_plus_patch16_dinov3.lvd1689m",
    }

    # https://hf-mirror.com/timm/vit_small_patch16_dinov3.lvd1689m/resolve/main/model.safetensors
    # https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/resolve/main/model.safetensors
    # https://hf-mirror.com/timm/vit_base_patch16_dinov3.lvd1689m/resolve/main/model.safetensors
    # https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/resolve/main/model.safetensors

    def __init__(self,
                 model_name="vits16",
                 pretrained=True,
                 gpu_id=0,
                 loss_type="Geodesic",
                 img_size=224):
        super(SixDRepNetDINO, self).__init__()
        self.gpu_id = gpu_id
        self.loss_type = loss_type
        self.model_name = model_name

        timm_name = self.VARIANTS.get(str(model_name).lower(), model_name)
        local_ckpt = pretrained if isinstance(pretrained, str) else None
        if local_ckpt is not None and not os.path.isfile(local_ckpt):
            raise FileNotFoundError(f"DINO checkpoint not found: {local_ckpt}")

        use_hub_weights = bool(pretrained) and local_ckpt is None
        try:
            model = timm.create_model(timm_name, pretrained=use_hub_weights, num_classes=0, img_size=img_size, dynamic_img_size=True)
        except TypeError:  # timm builds without dynamic_img_size support
            model = timm.create_model(timm_name, pretrained=use_hub_weights, num_classes=0, img_size=img_size)

        head_state = None
        if local_ckpt is not None:
            state = torch.load(local_ckpt, map_location="cpu")
            if isinstance(state, dict):
                for key in ("model", "model_state_dict", "state_dict"):
                    if key in state and isinstance(state[key], dict):
                        state = state[key]
                        break
            # checkpoints written by this class are keyed "model_net.*"; raw timm
            # files are not. Normalise, then split the regression head off so the
            # backbone always loads even if the head shape changed.
            if any(k.startswith("model_net.") for k in state):
                state = {k[len("model_net."):]: v for k, v in state.items()}
            head_state = {k[len("head."):]: v for k, v in state.items() if k.startswith("head.")}
            state = {k: v for k, v in state.items() if not k.startswith("head.")}
            res = model.load_state_dict(state, strict=False)
            print(f"[SixDRepNetDINO] backbone tensors loaded from {os.path.basename(local_ckpt)}: "
                  f"{len(state) - len(res.unexpected_keys)} "
                  f"(missing {len(res.missing_keys)}, unexpected {len(res.unexpected_keys)})")

        out_dim = getattr(model, "num_features", None) or model.embed_dim
        # print("vit_small_patch16_dinov3 --> ", out_dim)  # dim=384 / 21.7M (params) / 82 MB (memory)
        # print("vit_base_patch16_dinov3 --> ", out_dim)  # dim=768 / 85.8M (params) / 343 MB (memory)
        self.fea_dim = out_dim

        if loss_type == "Geodesic" or loss_type == "MSE": cls_dim = 6
        if loss_type == "Fisher": cls_dim = 9  # a 3 x 3 fisherMatrix

        # model.head = nn.Linear(out_dim, cls_dim)
        # self.model_net = model

        if head_state:
            try:
                model.head.load_state_dict(head_state)
                print("[SixDRepNetDINO] regression head restored from checkpoint")
            except RuntimeError as exc:
                print(f"[SixDRepNetDINO] head in checkpoint is not compatible, re-initialised ({exc})")

        model.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(out_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU6(inplace=True),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU6(inplace=True),
            nn.Linear(64, cls_dim),
        )
        
        for m in model.head:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

        self.model_net = model


    def forward_features(self, x):
        """Pooled backbone feature (B, fea_dim), i.e. before the regression head."""
        feats = self.model_net.forward_features(x)
        return self.model_net.forward_head(feats, pre_logits=True)

    def forward(self, x):
        x = self.model_net(x)
        if self.gpu_id == -1:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(x, False, self.gpu_id)
            if self.loss_type == "Fisher":
                return x  # a 3 x 3 fisherMatrix
        else:
            if self.loss_type == "Geodesic" or self.loss_type == "MSE":
                return utils.compute_rotation_matrix_from_ortho6d(x, True, self.gpu_id)
            if self.loss_type == "Fisher":
                return x  # a 3 x 3 fisherMatrix


def get_network(args):
    if args.network == 'repvgg':  # only RepVGG-B1g2
        return SixDRepNet  # the default backbone in 6DRepNet
    elif args.network == 'effnetv2':  # S / M / L, choose S/M
        return SixDRepNetEffNetV2
    elif args.network == 'tinyvit':  # 11m or 21m, choose 21m
        return SixDRepNetTinyViT
    elif args.network == 'dino':  # DINOv2 (14) / DINOv3 (16), see SixDRepNetDINO.VARIANTS
        return SixDRepNetDINO
    else:
        raise NotImplementedError()

############################################################################################################

"""
# https://arxiv.org/abs/2104.00298
# https://github.com/google/automl/tree/master/efficientnetv2
# https://pytorch.org/vision/main/models/efficientnetv2.html
ImageNet1K	Top1 Acc.	Params(TF)  FLOPs       acc@1   File size   GFLOPS  
EffNetV2-S	83.9%	    21.5M       8.4B        84.228  82.7 MB     8.37
EffNetV2-M	85.2%	    54.1M       24.7B       85.112  208.0 MB    24.58
EffNetV2-L	85.7%	    119.5M      56.3B       85.808  454.6 MB    56.08
"""
def get_EfficientNet_V2(config, model_name="S"):
    if model_name=="S":
        model = models.efficientnet_v2_s(weights='DEFAULT')
    if model_name=="M":
        model = models.efficientnet_v2_m(weights='DEFAULT')
    if model_name=="L":
        model = models.efficientnet_v2_l(weights='DEFAULT')
    
    out_dim = 1280  # always be the same dim number
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(out_dim, 512),
        nn.BatchNorm1d(512),
        nn.ReLU6(inplace=True),
        nn.Linear(512, 128),
        nn.BatchNorm1d(128),
        nn.ReLU6(inplace=True),
        nn.Linear(128, config.num_classes),
    )
    
    for m in model.classifier:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.zeros_(m.bias)
    return model

############################################################################################################
"""
# https://github.com/microsoft/Cream/tree/main/TinyViT
# Model	        Pretrain	Input	Acc@1	Acc@5	#Params	MACs	FPS
# TinyViT-5M	IN-1k	    224x224	79.1	94.8	5.4M	1.3G	3,060
# TinyViT-11M	IN-1k	    224x224	81.5	95.8	11M	    2.0G	2,468
# TinyViT-21M	IN-1k	    224x224	83.1	96.5	21M	    4.3G	1,571
"""
def get_TinyViT(config, pretrain=True, model_name="11m"):
    if model_name=="11m":
        model = tiny_vit_11m_224(pretrained=pretrain)
        out_dim = 448
    if model_name=="21m":
        model = tiny_vit_21m_224(pretrained=pretrain)
        out_dim = 576
    
    # print(model)  # for debug
    # model.head = nn.Linear(embed_dims[-1], num_classes)  # maybe (448, 1000) for tiny_vit_11m_224
    # model.head = nn.Linear(embed_dims[-1], num_classes)  # maybe (576, 1000) for tiny_vit_21m_224
    
    model.head = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(out_dim, 128),
        nn.BatchNorm1d(128),
        nn.ReLU6(inplace=True),
        nn.Linear(128, 64),
        nn.BatchNorm1d(64),
        nn.ReLU6(inplace=True),
        nn.Linear(64, config.num_classes),
    )
    
    for m in model.head:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.zeros_(m.bias)
    return model

############################################################################################################

