
import sys
import os
import warnings
warnings.filterwarnings("ignore")
import torch
import argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from backbone.repvgg import repvgg_model_convert
from src.model_v1 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO
# from src.model_v2 import SixDRepNet, SixDRepNetEffNetV2, SixDRepNetTinyViT, SixDRepNetDINO

parser = argparse.ArgumentParser(description='SixDRepNet Conversion')
parser.add_argument('load', metavar='LOAD', help='path to the weights file')
parser.add_argument('save', metavar='SAVE', help='path to the weights file')
parser.add_argument('--loss_type', default='Geodesic', help='Geodesic | MSE | Fisher | ', type=str)
parser.add_argument('--network', default='repvgg', help='repvgg | effnetv2s | effnetv2m | tinyvit | dinov3s | dinov3b ', type=str)
parser.add_argument('-a', '--arch', metavar='ARCH', default='RepVGG-B1g2')


def load_filtered_state_dict(model, snapshot):
    # By user apaszke from discuss.pytorch.org
    model_dict = model.state_dict()
    snapshot = {k: v for k, v in snapshot.items() if k in model_dict}
    model_dict.update(snapshot)
    model.load_state_dict(model_dict)


def convert():
    args = parser.parse_args()

    print('Loading model.')

    if args.network == "repvgg":
        model = SixDRepNet(backbone_name=args.arch, backbone_file='', 
            deploy=False, pretrained=False, loss_type=args.loss_type)
    if args.network == "effnetv2s":
        model = SixDRepNetEffNetV2(pretrained=False, gpu_id=0, model_name="S", loss_type=args.loss_type)
    if args.network == "effnetv2m":
        model = SixDRepNetEffNetV2(pretrained=False, gpu_id=0, model_name="M", loss_type=args.loss_type)
    if args.network == "tinyvit":
        model = SixDRepNetTinyViT(pretrained=False, gpu_id=0, loss_type=args.loss_type)
    if args.network == "dinov3s":
        model = SixDRepNetDINO(model_name="vits16", pretrained=False, gpu_id=0, loss_type=args.loss_type)
    if args.network == "dinov3b":
        model = SixDRepNetDINO(model_name="vitb16",pretrained=False, gpu_id=0, loss_type=args.loss_type)

    # Load snapshot
    saved_state_dict = torch.load(args.load)

    load_filtered_state_dict(model, saved_state_dict['model_state_dict'])
    print('Converting model.')
    repvgg_model_convert(model, save_path=args.save)
    print('Done.')

if __name__ == '__main__':
    convert()

# For reparameterization the trained models into inference-models use the convert script.
# python tools/convert.py input-model.tar output-model.pth





