
# @ Huayi Zhou (zhouhuayi@szu.edu.cn)

import os
import sys
import json
import cv2
import argparse
from tqdm import tqdm
from tqdm.contrib import tzip
from scipy.spatial.transform import Rotation
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src import utils

########################################################################################################
# python tools/zip_dad3dheads.py --root_dir datasets/DAD3DHeads/ --mode val
# Origimal/Left heads number in DAD3DHeads with phase val: 4312 / 4312

# python tools/zip_dad3dheads.py --root_dir datasets/DAD3DHeads/ --mode train
# Origimal/Left heads number in DAD3DHeads with phase train: 37840 / 37840

# python tools/zip_dad3dheads.py --root_dir datasets/DAD3DHeads/ --mode test
# Origimal/Left heads number in DAD3DHeads with phase test: 2746 / 2746
########################################################################################################

def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser(description='Create a zipped .npz file from datasets root dir. For head pose analysis.')
    parser.add_argument('--root_dir = ', dest='root_dir', help='root directory of the datasets files', default='./datasets/DAD3DHeads', type=str)
    parser.add_argument('--mode', dest='mode', help='subset name. train | val | test', default='val', type=str)
    parser.add_argument("--img_size", type=int, default=256, help="output image size")
    args = parser.parse_args()

    return args

# DAD-3DHeads-codes/model_training/model/flame.py
def limit_angle(angle, pi = 180.0):
    """
    Angle should be in degrees, not in radians.
    If you have an angle in radians - use the function radians_to_degrees.
    """
    if angle < -pi:
        k = -2 * (int(angle / pi) // 2)
        angle = angle + k * pi
    if angle > pi:
        k = 2 * ((int(angle / pi) + 1) // 2)
        angle = angle - k * pi
    return angle

def raw_pose_labels_filter(raw_data_list, is_full_range):
    imgs_list, anno_list = [], []
    
    for raw_data in tqdm(raw_data_list):    
        [item_id, img_path, annotation_path, bbox] = raw_data
        
        anno_json_dict = json.load(open(annotation_path, "r"))
        # vertices3d = np.array(anno_json_dict["vertices"], dtype=np.float32)  # (5023, 3)
        # please refer https://github.com/PinataFarms/DAD-3DHeads for vertices3d --> vertices2d (68, 2)
        model_view_matrix = np.array(anno_json_dict["model_view_matrix"], dtype=np.float32)  # (4, 4)
        # projection_matrix = np.array(anno_json_dict["projection_matrix"], dtype=np.float32)  # (4, 4)
        
        # Following the DAD-3DHeads Benchmarks https://github.com/PinataFarms/DAD-3DHeads/issues/13
        # https://github.com/PinataFarms/DAD-3DHeads/blob/main/dad_3dheads_benchmark/benchmark.py#L68
        rot_180 = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])  # around X-axis
        mv = rot_180 @ model_view_matrix
        rotation_matrix = mv[:3, :3]
        
        '''(pitch, yaw, roll) in degrees (rot_mat ==> euler_angles is not accurate for the gimbal lock)'''
        rot_mat_2 = np.transpose(rotation_matrix.copy())
        angle = Rotation.from_matrix(rot_mat_2).as_euler("xyz", degrees=True)
        roll, pitch, yaw = list(map(limit_angle, [angle[2], angle[0] - 180, angle[1]]))
        
        while abs(pitch) > 180: pitch = pitch - pitch/abs(pitch)*360
        while abs(yaw) > 180: yaw = yaw - yaw/abs(yaw)*360
        while abs(roll) > 180: roll = roll - roll/abs(roll)*360
        euler_angles = [pitch, yaw, roll]
        
        is_front_face = (abs(pitch) < 90) and (abs(yaw) < 90) and (abs(roll) < 90)
        if not is_full_range and is_front_face:  # front face with each euler angle in range (-90, 90)
            continue
        
        imgs_list.append(img_path)
        anno_list.append([bbox, rotation_matrix.tolist(), euler_angles])

    return imgs_list, anno_list

if __name__ == '__main__':

    args = parse_args()

    is_full_range = True
    assert is_full_range == True, "We now only apply DAD3DHeads for full_range HPE task."

    json_file_name = os.path.join(args.root_dir, args.mode, '{}.json'.format(args.mode))
    print(json_file_name)
    json_dict_list = json.load(open(json_file_name, "r"))
    raw_data_list = []
    for json_dict in json_dict_list:
        item_id = json_dict["item_id"]
        # img_path = json_dict["img_path"]
        # annotation_path = json_dict["annotation_path"]
        bbox = json_dict["bbox"]  # [x, y, w, h] format
        # keys: {"quality","gender","expression","age","occlusions","pose","standard light"}
        # attr = json_dict["attributes"]  
        img_path = os.path.join(args.root_dir, args.mode, "images", item_id+".png")
        annotation_path = os.path.join(args.root_dir, args.mode, "annotations", item_id+".json")
        raw_data_list.append([item_id, img_path, annotation_path, bbox])

    imgs_list, anno_list = raw_pose_labels_filter(raw_data_list, is_full_range)
    print('Origimal/Left heads number in DAD3DHeads with phase {}:'.format(args.mode), len(raw_data_list), "/", len(imgs_list))


    out_imgs_list = []
    out_poses_list = []
    out_bboxes_list = []
    for img_path, anno_item in tzip(imgs_list, anno_list):
        [bbox, rotation_matrix, euler_angles] = anno_item
        # [x, y, w, h] = bbox

        # out_imgs_list.append(cv2.imread(img_path))  # the original image size
        out_imgs_list.append(img_path)  # the original image path
        
        [pitch, yaw, roll] = euler_angles
        cont_labels = np.array([yaw, pitch, roll])
        out_poses_list.append(cont_labels)

        out_bboxes_list.append(bbox)

    print("Saving file ...")
    output_file_path = os.path.join(args.root_dir, 'DAD3D_{}.npz'.format(args.mode))
    np.savez(output_file_path, image=out_imgs_list, pose=np.array(out_poses_list), bbox=np.array(out_bboxes_list))

