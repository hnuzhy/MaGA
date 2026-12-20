#!/usr/bin/env python
"""Convert the PASCAL3D+ .mat annotations into per-object JSON files.

This is a one-off preparation step (run it before training):

    python tools/prepare_pascal3d.py --data_dir datasets/PASCAL3D
    python tools/prepare_pascal3d.py --data_dir datasets/PASCAL3D --force     # rebuild

It mirrors the annotation parsing of the original RobustRotReg repo
(`data/Pascal3D/Pascal3D.py`: create_json_annotations + split_json_annotations),
but writes ONE json per object instance straight away (the original used a two
step json_tmp -> json_annotation pipeline) and stores the rotation matrix R
instead of the raw camera parameters, so the dataset does not have to rebuild
the camera model on every epoch.

Output: <release>/json_annotation/{index}.json with

    {"filename": "aeroplane_imagenet/n02690373_10001.JPEG",
     "class": 1,                     # 1..12, see PascalClasses
     "bbox": [x1, y1, x2, y2],       # image coordinates
     "R": [r00..r22],                # 3x3 row-major object-to-camera rotation
     "angle": [az, el, theta],       # degrees, kept for reference
     "is_hard": false,               # occluded or truncated or difficult
     "occluded": false, "truncated": false, "difficult": false,
     "cad_index": 7}
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import scipy.io


# --------------------------------------------------------------------------- #
# constants / classes
# --------------------------------------------------------------------------- #
DATASET_FOLDER_NAME = 'PASCAL3D+_release1.1'
JSON_ANNOTATION_FOLDER = 'json_annotation'

PASCAL_CLASSES = ['aeroplane', 'bicycle', 'boat', 'bottle', 'bus', 'car',
                  'chair', 'diningtable', 'motorbike', 'sofa', 'train', 'tvmonitor']
CLASS_TO_INDEX = {name: i + 1 for i, name in enumerate(PASCAL_CLASSES)}   # 1..12


class PascalParseError(Exception):
    pass


# --------------------------------------------------------------------------- #
# .mat helpers (ported verbatim from the original repo, numpy-2 clean)
# --------------------------------------------------------------------------- #
def get_mat_element(data):
    while isinstance(data, np.ndarray):
        if len(data) == 0:
            raise PascalParseError("Encountered Empty List")
        if len(data) > 1:
            x = data[0]
            for y in data:
                if y != x:
                    raise PascalParseError("ambiguous element")
        data = data[0]
    return data


def get_mat_list(data):
    data_old = data
    while len(data) == 1:
        data_old = data
        data = data[0]
    if isinstance(data, np.void):
        return data_old
    return data


def pascal3d_get_bbox(data):
    if 'bbox' in data.dtype.names:
        return list(map(float, get_mat_list(data['bbox'])))
    raise PascalParseError("could not parse bounding box")


def pascal3d_get_class(data):
    class_str = str(get_mat_element(data['class'])).lower()
    if class_str not in CLASS_TO_INDEX:
        raise PascalParseError("unknown class: {}".format(class_str))
    return CLASS_TO_INDEX[class_str]


def parse_single_angle(viewpoint, angle_name):
    names = viewpoint.dtype.names
    if angle_name in names:
        try:
            return float(get_mat_element(viewpoint[angle_name]))
        except PascalParseError:
            pass
    coarse = angle_name + "_coarse"
    if coarse in names:
        return float(get_mat_element(viewpoint[coarse]))
    raise PascalParseError("no angle found")


def pascal3d_get_angle(data):
    viewpoint = get_mat_element(data['viewpoint'])
    az = parse_single_angle(viewpoint, 'azimuth')
    el = parse_single_angle(viewpoint, 'elevation')
    th = parse_single_angle(viewpoint, 'theta')
    # the original treats an all-zero viewpoint as "not entered"
    if az == 0 and el == 0 and th == 0:
        raise PascalParseError("angle probably not entered")
    return [az, el, th]


def pascal3d_get_point(data):
    viewpoint = get_mat_element(data['viewpoint'])
    return [float(get_mat_element(viewpoint['px'])), float(get_mat_element(viewpoint['py']))]


def pascal3d_get_distance(data):
    viewpoint = get_mat_element(data['viewpoint'])
    return float(get_mat_element(viewpoint['distance']))


# --------------------------------------------------------------------------- #
# camera model -> rotation (ported verbatim from the original repo)
# --------------------------------------------------------------------------- #
def RQ(A):
    to_qr = A.transpose()[:, ::-1]
    Qhat, Rhat = np.linalg.qr(to_qr)
    return (Rhat[::-1, ::-1].transpose()), Qhat[:, ::-1].transpose()


def split_camera_matrix(P):
    extrinsic = np.zeros((4, 4))
    extrinsic[3, 3] = 1
    r, q = RQ(P[:3, :3])
    for i in range(3):
        if r[i, i] < 0:
            q[i, :] *= -1
            r[:, i] *= -1
    if np.linalg.det(q) <= 0:
        raise PascalParseError("camera split gave a reflection")
    extrinsic[:3, :3] = q
    intrinsic = r
    intrinsic /= intrinsic[2, 2]
    extrinsic[:3, 3] = np.linalg.solve(intrinsic, P[:3, 3])
    if np.max((intrinsic @ extrinsic[:3, :] - P).reshape(-1)) > 0.1:
        raise PascalParseError("camera split check failed")
    return intrinsic, extrinsic


def get_camera_matrix(camera, principal_point, angle, image_size, distance):
    f = np.prod(camera)
    a = angle[0] * np.pi / 180
    e = angle[1] * np.pi / 180
    th = angle[2] * np.pi / 180
    C = np.zeros(3)
    C[0] = distance * np.cos(e) * np.sin(a)
    C[1] = -distance * np.cos(e) * np.cos(a)
    C[2] = distance * np.sin(e)

    a = -a
    e = e - np.pi / 2
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    R = Rx @ Rz

    R2d = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    intrinsic = np.array([[f, 0, 0], [0, f, 0], [0, 0, -1]])
    intrinsic_w_rot = R2d @ intrinsic
    y_flip = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]])
    intrinsic_w_flip = y_flip @ intrinsic_w_rot
    pp = principal_point
    trans_mat = np.array([[1.0, 0, pp[0]], [0, 1, pp[1]], [0, 0, 1]])
    intrinsic_w_trans = trans_mat @ intrinsic_w_flip

    extrinsic = np.zeros((4, 4))
    extrinsic[:3, :3] = R
    extrinsic[3, 3] = 1
    extrinsic[:3, 3] = -R @ C
    return intrinsic_w_trans @ extrinsic[:3, :]


def get_camera_parameters(cam, principal_point, angle, image_size, distance):
    P = get_camera_matrix(cam, principal_point, angle, image_size, distance)
    return split_camera_matrix(P)


def pascal_camera_params(data):
    viewpoint = get_mat_element(data['viewpoint'])
    try:
        focal = float(get_mat_element(viewpoint['focal']))
    except PascalParseError:
        focal = 1.0
    try:
        viewport = float(get_mat_element(viewpoint['viewport']))
    except PascalParseError:
        viewport = 3000.0
    return focal, viewport


# --------------------------------------------------------------------------- #
# one .mat -> list of object dicts
# --------------------------------------------------------------------------- #
def parse_mat(mat_path, folder, image_size):
    mat = scipy.io.loadmat(mat_path)
    record = get_mat_element(mat['record'])
    # always forward slashes: the split files and the dataset build paths with '/'
    filename = '{}/{}'.format(folder, str(get_mat_element(record['filename'])))

    out = []
    for obj in get_mat_list(record['objects']):
        try:
            bbox = pascal3d_get_bbox(obj)
            class_idx = pascal3d_get_class(obj)
            angle = pascal3d_get_angle(obj)
            px, py = pascal3d_get_point(obj)
            distance = pascal3d_get_distance(obj)
            camera = pascal_camera_params(obj)
            cad_index = int(get_mat_element(obj['cad_index']))
            occluded = bool(get_mat_element(obj['occluded']))
            truncated = bool(get_mat_element(obj['truncated']))
            difficult = bool(get_mat_element(obj['difficult']))
            _, extrinsic = get_camera_parameters(camera, np.array([px, py]), angle, image_size, distance)
        except (PascalParseError, ValueError, np.linalg.LinAlgError):
            continue

        out.append({
            'filename': filename,
            'class': class_idx,
            'bbox': [float(v) for v in bbox],
            'R': [float(v) for v in np.asarray(extrinsic[:3, :3]).reshape(-1)],
            'angle': [float(v) for v in angle],
            'is_hard': bool(occluded or truncated or difficult),
            'occluded': occluded,
            'truncated': truncated,
            'difficult': difficult,
            'cad_index': cad_index,
        })
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def resolve_release_dir(data_dir):
    cand = os.path.join(data_dir, DATASET_FOLDER_NAME)
    if os.path.isdir(os.path.join(cand, 'Annotations')):
        return cand
    if os.path.isdir(os.path.join(data_dir, 'Annotations')):
        return data_dir
    raise SystemExit('could not find the PASCAL3D+ release under {} '
                     '(expected {}/{} or {}/Annotations)'.format(data_dir, data_dir, DATASET_FOLDER_NAME, data_dir))


def main():
    parser = argparse.ArgumentParser(description='Prepare PASCAL3D+ json annotations')
    parser.add_argument('--data_dir', default='datasets/PASCAL3D',
                        help='folder that contains PASCAL3D+_release1.1')
    parser.add_argument('--out_dir', default=None,
                        help='where to write json_annotation/ (default: inside the release folder; '
                             'set this if you want the 34k json files on another disk)')
    parser.add_argument('--force', action='store_true', help='rebuild even if json_annotation exists')
    args = parser.parse_args()

    release = resolve_release_dir(args.data_dir)
    ann_root = os.path.join(release, 'Annotations')
    out_dir = args.out_dir if args.out_dir else os.path.join(release, JSON_ANNOTATION_FOLDER)

    if os.path.isdir(out_dir) and not args.force:
        n = len([f for f in os.listdir(out_dir) if f.endswith('.json')])
        print('json_annotation already exists ({} files) -> {}'.format(n, out_dir))
        print('use --force to rebuild it')
        return

    os.makedirs(out_dir, exist_ok=True)
    if args.force:
        for f in os.listdir(out_dir):
            if f.endswith('.json'):
                os.remove(os.path.join(out_dir, f))

    folders = sorted(d for d in os.listdir(ann_root) if os.path.isdir(os.path.join(ann_root, d)))
    print('annotations root : {}'.format(ann_root))
    print('output           : {}'.format(out_dir))
    print('folders          : {}'.format(len(folders)))

    t0 = time.time()
    total_files = 0
    total_objects = 0
    failed_files = 0
    per_class = {name: 0 for name in PASCAL_CLASSES}

    for folder in folders:
        folder_dir = os.path.join(ann_root, folder)
        files = sorted(f for f in os.listdir(folder_dir) if f.endswith('.mat'))
        for fname in files:
            total_files += 1
            try:
                objects = parse_mat(os.path.join(folder_dir, fname), folder, image_size=(480, 640, 3))
            except Exception:
                objects = []
            if not objects:
                failed_files += 1
                continue
            for obj in objects:
                path = os.path.join(out_dir, '{}.json'.format(total_objects))
                with open(path, 'w') as f:
                    json.dump(obj, f)
                per_class[PASCAL_CLASSES[obj['class'] - 1]] += 1
                total_objects += 1
        print('  {:<24s} {:5d} files -> running total {:6d} objects'.format(folder, len(files), total_objects))

    print('\ndone in {:.1f}s'.format(time.time() - t0))
    print('  .mat files parsed : {}'.format(total_files))
    print('  object instances  : {}'.format(total_objects))
    print('  files with 0 valid objects : {} ({:.2f}%)'.format(
        failed_files, 100.0 * failed_files / max(total_files, 1)))
    print('  per class:')
    for name, c in per_class.items():
        print('    {:<14s} {:6d}'.format(name, c))


if __name__ == '__main__':
    main()

'''
annotations root : datasets/PASCAL3D\PASCAL3D+_release1.1\Annotations
output           : datasets/PASCAL3D\PASCAL3D+_release1.1\json_annotation
folders          : 24
  aeroplane_imagenet        1955 files -> running total   1965 objects
  aeroplane_pascal           676 files -> running total   2822 objects
  bicycle_imagenet          1306 files -> running total   4164 objects
  bicycle_pascal             571 files -> running total   4904 objects
  boat_imagenet             2158 files -> running total   7473 objects
  boat_pascal                516 files -> running total   8247 objects
  bottle_imagenet           1492 files -> running total   9773 objects
  bottle_pascal              768 files -> running total  11093 objects
  bus_imagenet              1080 files -> running total  12177 objects
  bus_pascal                 430 files -> running total  12731 objects
  car_imagenet              5475 files -> running total  18355 objects
  car_pascal                1229 files -> running total  20228 objects
  chair_imagenet            1033 files -> running total  21281 objects
  chair_pascal              1298 files -> running total  23790 objects
  diningtable_imagenet      2313 files -> running total  26103 objects
  diningtable_pascal         641 files -> running total  26591 objects
  motorbike_imagenet        1220 files -> running total  27845 objects
  motorbike_pascal           536 files -> running total  28524 objects
  sofa_imagenet             1266 files -> running total  29977 objects
  sofa_pascal                695 files -> running total  30511 objects
  train_imagenet            1308 files -> running total  31814 objects
  train_pascal               550 files -> running total  32406 objects
  tvmonitor_imagenet        1251 files -> running total  33658 objects
  tvmonitor_pascal           595 files -> running total  34436 objects

done in 128.1s
  .mat files parsed : 30362
  object instances  : 34436
  files with 0 valid objects : 956 (3.15%)
  per class:
    aeroplane        2822
    bicycle          2082
    boat             3343
    bottle           2846
    bus              1638
    car              7497
    chair            3562
    diningtable      2801
    motorbike        1933
    sofa             1987
    train            1895
    tvmonitor        2030
'''