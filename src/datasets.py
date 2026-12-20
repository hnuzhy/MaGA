
import os
import cv2
import pandas as pd
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import torch
from torch.utils.data.dataset import Dataset
from torchvision import transforms

from src import utils

def get_list_from_filenames(file_path):
    # input:    relative path to .txt file with file names
    # output:   list of relative path names
    print(file_path)
    with open(file_path) as f:
        lines = f.read().splitlines()
    return lines


# --- shared augmentation helpers for the K-view (route 1) training ---------
def _augment_view(img):
    """Label-preserving photometric / geometric jitter, applied on a PIL image.

    Used by the K-view datasets (BIWI, Pose_300W_LP): these perturbations do not
    change the head pose, so the K views of one sample keep a single label.
    """
    if np.random.random_sample() < 0.70:
        img = ImageEnhance.Brightness(img).enhance(np.random.uniform(0.75, 1.25))
    if np.random.random_sample() < 0.50:
        img = ImageEnhance.Contrast(img).enhance(np.random.uniform(0.80, 1.20))
    if np.random.random_sample() < 0.30:
        img = ImageEnhance.Color(img).enhance(np.random.uniform(0.60, 1.40))

    if np.random.random_sample() < 0.30:
        img = img.filter(ImageFilter.GaussianBlur(radius=np.random.uniform(0.3, 1.2)))
    elif np.random.random_sample() < 0.20:
        img = ImageEnhance.Sharpness(img).enhance(np.random.uniform(0.5, 2.0))

    # small rotation: disabled -- PIL rotate keeps the canvas size, so corners
    # go black and the crop statistics shift (matches the BIWI ablation)
    # if np.random.random_sample() < 0.30:
    #     img = img.rotate(np.random.uniform(-8.0, 8.0), resample=Image.BILINEAR)

    if np.random.random_sample() < 0.10:
        img = img.convert('L').convert('RGB')

    return img


def _mild_cutout(t, p=0.15, max_area=0.12):
    """Mild cutout on the normalised tensor; 0.0 is the per-channel ImageNet mean."""
    if np.random.random_sample() >= p:
        return t
    _, h, w = t.shape
    area = h * w * max_area * np.random.uniform(0.3, 1.0)
    aspect = np.random.uniform(0.5, 2.0)
    ch = int(round(np.sqrt(area / aspect)))
    cw = int(round(np.sqrt(area * aspect)))
    if ch <= 0 or cw <= 0 or ch >= h or cw >= w:
        return t
    y0 = np.random.randint(0, h - ch)
    x0 = np.random.randint(0, w - cw)
    t = t.clone()
    t[:, y0:y0 + ch, x0:x0 + cw] = 0.0
    return t

    
class AFLW2000(Dataset):
    def __init__(self, data_dir, filename_path, transform, img_ext='.jpg', annot_ext='.mat', image_mode='RGB'):
        self.data_dir = data_dir
        self.transform = transform
        self.img_ext = img_ext
        self.annot_ext = annot_ext
        filename_list = get_list_from_filenames(filename_path)

        self.X_train = filename_list
        self.y_train = filename_list
        self.image_mode = image_mode
        self.length = len(filename_list)

        print("dataset samples:", self.length)

    def __getitem__(self, index):
        img = Image.open(os.path.join(self.data_dir, self.X_train[index] + self.img_ext))
        img = img.convert(self.image_mode)
        mat_path = os.path.join(self.data_dir, self.y_train[index] + self.annot_ext)

        # Crop the face loosely
        pt2d = utils.get_pt2d_from_mat(mat_path)
        # x_min = min(pt2d[0,:])
        # y_min = min(pt2d[1,:])
        # x_max = max(pt2d[0,:])
        # y_max = max(pt2d[1,:])

        pt2d_x, pt2d_y = pt2d[0,:], pt2d[1,:]
        pt2d_idx, pt2d_idy = pt2d_x>0.0, pt2d_y>0.0  # remove negative value.
        pt2d_id = pt2d_idx
        if sum(pt2d_idx) > sum(pt2d_idy):
            pt2d_id = pt2d_idy
        pt2d_x = pt2d_x[pt2d_id]
        pt2d_y = pt2d_y[pt2d_id]
        
        # Crop the face loosely
        x_min = int(min(pt2d_x))
        x_max = int(max(pt2d_x))
        y_min = int(min(pt2d_y))
        y_max = int(max(pt2d_y))


        '''
        k = 0.20
        x_min -= 2 * k * abs(x_max - x_min)
        y_min -= 2 * k * abs(y_max - y_min)
        x_max += 2 * k * abs(x_max - x_min)
        y_max += 0.6 * k * abs(y_max - y_min)
        img = img.crop((int(x_min), int(y_min), int(x_max), int(y_max)))
        '''

        ############################################################
        img_w, img_h = img.size
        h = y_max-y_min
        w = x_max-x_min
        h = w = max(h, w)  # hint 1: we want get a squared face bbox <<<------
        
        ad = 0.2  # padding head or face (Following the FSA-Net which sets ad = 0.6)
        new_x_min = max(int(x_min - ad * w), 0)
        new_x_max = min(int(x_max + ad * w), img_w - 1)
        new_y_min = max(int(y_min - ad * h * 2), 0)  # hint 2: give more area above the top face <<<------
        new_y_max = min(int(y_max + ad * h), img_h - 1)

        # hint 3: we do not want to change the face shape very much <<<------
        left, top, right, bottom = new_x_min, new_y_min, new_x_max, new_y_max
        temph, tempw = bottom - top, right - left  
        if temph > tempw: pad_top, pad_bottom, pad_left, pad_right = 0, 0, int((temph-tempw)/2), int((temph-tempw)/2)
        else: pad_top, pad_bottom, pad_left, pad_right = int((tempw-temph)/2), int((tempw-temph)/2), 0, 0   
        
        if left-pad_left < 0: new_x_min, new_left = 0, abs(left-pad_left)
        else: new_x_min, new_left = left-pad_left, 0
        
        if top-pad_top < 0: new_y_min, new_top = 0, abs(top-pad_top)
        else: new_y_min, new_top = top-pad_top, 0
        
        if right+pad_right > img_w-1: new_x_max, new_right = img_w-1, right+pad_right-img_w+1
        else: new_x_max, new_right = right+pad_right, 0
        
        if bottom+pad_bottom > img_h-1: new_y_max, new_bottom = img_h-1, bottom+pad_bottom-img_h+1
        else: new_y_max, new_bottom = bottom+pad_bottom, 0

        img_crop = img.crop((new_x_min, new_y_min, new_x_max, new_y_max))
        width, height = img_crop.size
        new_width = width + new_right + new_left
        new_height = height + new_top + new_bottom
        img_padded = Image.new(img_crop.mode, (new_width, new_height), (0, 0, 0))
        img_padded.paste(img_crop, (new_left, new_top))    
        img = img_padded.resize([224, 224])
        ############################################################

        # We get the pose in radians
        pose = utils.get_ypr_from_mat(mat_path)
        # And convert to degrees.
        pitch = pose[0] * 180 / np.pi
        yaw = pose[1] * 180 / np.pi
        roll = pose[2] * 180 / np.pi

        while abs(pitch) > 180: pitch = pitch - pitch/abs(pitch)*360
        while abs(yaw) > 180: yaw = yaw - yaw/abs(yaw)*360
        while abs(roll) > 180: roll = roll - roll/abs(roll)*360
        pitch = np.clip(pitch, -89.99, 89.99)
        yaw = np.clip(yaw, -89.99, 89.99)
        roll = np.clip(roll, -89.99, 89.99)
        yaw = yaw * np.pi / 180.0  # similar to azimuth / az
        pitch = pitch * np.pi / 180.0  # similar to theta / th
        roll = roll * np.pi / 180.0  # similat elevation / el

        R = utils.get_R(pitch, yaw, roll)

        labels = torch.FloatTensor([yaw, pitch, roll])

        if self.transform is not None:
            img = self.transform(img)

        return img, torch.FloatTensor(R), labels, self.X_train[index]

    def __len__(self):
        # 2,000
        return self.length


class BIWI(Dataset):
    """BIWI dataset with optional K-view augmentation.

    With ``K == 1`` the behaviour is unchanged (one image per sample, shape
    ``(3, H, W)``). With ``K > 1`` and ``train_mode`` on, ``__getitem__``
    returns a stack of K differently augmented views of the same face, shape
    ``(K, 3, H, W)``; the DataLoader then yields ``(B, K, 3, H, W)``.

    The horizontal flip is decided **once per sample and shared by all K
    views** (the label flips with it: yaw and roll negate), so every view of a
    sample shares one ground-truth rotation and the views can be fused against
    a common target. Within-sample diversity therefore comes from the
    label-preserving perturbations only: crop jitter (the base transform is
    re-sampled per view), brightness / contrast / saturation, blur and
    sharpness, small rotation, grayscale, and a mild cutout.
    """

    def __init__(self, data_dir, filename_path, transform, image_mode='RGB', train_mode=True, K=1,
                 flip_views=False):
        self.data_dir = data_dir
        self.transform = transform

        d = np.load(filename_path)
        
        x_data = d['image']
        y_data = d['pose']
        self.X_train = x_data
        self.y_train = y_data
        self.image_mode = image_mode
        self.train_mode = train_mode
        self.K = int(K)
        self.flip_views = bool(flip_views)
        self.length = len(x_data)

        print("dataset samples:", self.length, "| views per sample:", self.K)

    def __getitem__(self, index):
        img = Image.fromarray(np.uint8(self.X_train[index]))
        img = img.convert(self.image_mode)

        img = img.resize([224, 224])  # adjusted into this in 2026-11-11

        roll = self.y_train[index][2]/180*np.pi
        yaw = self.y_train[index][0]/180*np.pi
        pitch = self.y_train[index][1]/180*np.pi

        if self.train_mode:
            # Flip? Decided once per sample so all K views share one label.
            rnd = np.random.random_sample()
            if rnd < 0.5:
                yaw = -yaw
                roll = -roll
                img = img.transpose(Image.FLIP_LEFT_RIGHT)

            # Blur? (K > 1 draws blur from _augment_view instead)
            if self.K == 1:
                rnd = np.random.random_sample()
                if rnd < 0.05:
                    img = img.filter(ImageFilter.BLUR)

        R = utils.get_R(pitch, yaw, roll)

        if self.transform is not None:
            if self.train_mode and self.K > 1:
                views = []
                for k in range(self.K):
                    v = _augment_view(img)
                    # fixed flip composition: the second half of the views is a
                    # mirrored copy. The loss un-mirrors those predictions with
                    # S R S, so the group explicitly contains a flip pair and the
                    # consistency term becomes a flip-equivariance constraint.
                    if self.flip_views and k >= self.K // 2:
                        v = v.transpose(Image.FLIP_LEFT_RIGHT)
                    views.append(_mild_cutout(self.transform(v)))
                img = torch.stack(views, 0)  # (K, 3, H, W)
            else:
                img = self.transform(img)

        # Get target tensors
        cont_labels = torch.FloatTensor([yaw, pitch, roll])
        return img, torch.FloatTensor(R), cont_labels, self.X_train[index]

    def __len__(self):
        # 15,667
        return self.length



class Pose_300W_LP(Dataset):
    """300W-LP with optional K-view augmentation (route 1 consistency training).

    Same contract as ``BIWI``: with ``K == 1`` the behaviour is unchanged; with
    ``K > 1`` and ``train_mode`` on, ``__getitem__`` returns ``(K, 3, H, W)`` --
    K differently augmented crops of the same face.

    The face crop box is resampled for every view (its ``k`` jitter is part of
    the augmentation), and the horizontal flip is decided once per sample and
    shared by all views, so every view keeps the same ground-truth rotation.
    The expensive part -- opening the JPEG and parsing the .mat -- happens once
    per sample, not once per view.
    """

    # Head pose from 300W-LP dataset
    def __init__(self, data_dir, filename_path, transform, img_ext='.jpg', annot_ext='.mat', image_mode='RGB',
                 train_mode=True, K=1, flip_views=False):
        self.data_dir = data_dir
        self.transform = transform
        self.img_ext = img_ext
        self.annot_ext = annot_ext
        filename_list = get_list_from_filenames(filename_path)

        self.X_train = filename_list
        self.y_train = filename_list
        self.image_mode = image_mode
        self.train_mode = train_mode
        self.K = int(K)
        self.flip_views = bool(flip_views)
        self.length = len(filename_list)

        print("dataset samples:", self.length, "| views per sample:", self.K)

    def __getitem__(self, index):
        img = Image.open(os.path.join(self.data_dir, self.X_train[index] + self.img_ext))
        img = img.convert(self.image_mode)
        mat_path = os.path.join(self.data_dir, self.y_train[index] + self.annot_ext)

        img_w, img_h = img.size
    
        # Crop the face loosely V1 (a bad version with bugs)
        # pt2d = utils.get_pt2d_from_mat(mat_path)
        # x_min = min(pt2d[0, :])
        # y_min = min(pt2d[1, :])
        # x_max = max(pt2d[0, :])
        # y_max = max(pt2d[1, :])

        # Crop the face loosely V2 (a better version)
        pt2d_x, pt2d_y = utils.get_pt2d_from_mat_v2(mat_path, img_w)
        x_min = int(min(pt2d_x))
        x_max = int(max(pt2d_x))
        y_min = int(min(pt2d_y))
        y_max = int(max(pt2d_y))

        # We get the pose in radians
        pose = utils.get_ypr_from_mat(mat_path)
        # And convert to degrees.
        pitch = pose[0] * 180 / np.pi
        yaw = pose[1] * 180 / np.pi
        roll = pose[2] * 180 / np.pi

        while abs(pitch) > 180: pitch = pitch - pitch/abs(pitch)*360
        while abs(yaw) > 180: yaw = yaw - yaw/abs(yaw)*360
        while abs(roll) > 180: roll = roll - roll/abs(roll)*360
        pitch = np.clip(pitch, -89.99, 89.99)
        yaw = np.clip(yaw, -89.99, 89.99)
        roll = np.clip(roll, -89.99, 89.99)

        def crop_face_old(img_ori):
            k = np.random.random_sample() * 0.2 + 0.2  # k = 0.2 to 0.40
            cx_min = x_min - 0.6 * k * abs(x_max - x_min)
            cy_min = y_min - 2 * k * abs(y_max - y_min)
            cx_max = x_max + 0.6 * k * abs(x_max - x_min)
            cy_max = y_max + 0.6 * k * abs(y_max - y_min)
            return img_ori.crop((int(cx_min), int(cy_min), int(cx_max), int(cy_max)))

        def crop_face(img_ori):
            # img_w, img_h = img_ori.size
            h = y_max-y_min
            w = x_max-x_min
            h = w = max(h, w)  # hint 1: we want get a squared face bbox <<<------
            
            ad = 0.2  # padding head or face (Following the FSA-Net which sets ad = 0.6)
            new_x_min = max(int(x_min - ad * w), 0)
            new_x_max = min(int(x_max + ad * w), img_w - 1)
            new_y_min = max(int(y_min - ad * h * 2), 0)  # hint 2: give more area above the top face <<<------
            new_y_max = min(int(y_max + ad * h), img_h - 1)

            # hint 3: we do not want to change the face shape very much <<<------
            left, top, right, bottom = new_x_min, new_y_min, new_x_max, new_y_max
            temph, tempw = bottom - top, right - left  
            if temph > tempw: pad_top, pad_bottom, pad_left, pad_right = 0, 0, int((temph-tempw)/2), int((temph-tempw)/2)
            else: pad_top, pad_bottom, pad_left, pad_right = int((tempw-temph)/2), int((tempw-temph)/2), 0, 0   
            
            if left-pad_left < 0: new_x_min, new_left = 0, abs(left-pad_left)
            else: new_x_min, new_left = left-pad_left, 0
            
            if top-pad_top < 0: new_y_min, new_top = 0, abs(top-pad_top)
            else: new_y_min, new_top = top-pad_top, 0
            
            if right+pad_right > img_w-1: new_x_max, new_right = img_w-1, right+pad_right-img_w+1
            else: new_x_max, new_right = right+pad_right, 0
            
            if bottom+pad_bottom > img_h-1: new_y_max, new_bottom = img_h-1, bottom+pad_bottom-img_h+1
            else: new_y_max, new_bottom = bottom+pad_bottom, 0

            img_crop = img_ori.crop((new_x_min, new_y_min, new_x_max, new_y_max))

            width, height = img_crop.size
            new_width = width + new_right + new_left
            new_height = height + new_top + new_bottom
            img_padded = Image.new(img_crop.mode, (new_width, new_height), (0, 0, 0))
            img_padded.paste(img_crop, (new_left, new_top))    
            img_padded = img_padded.resize([224, 224])

            return img_padded
            

        if self.train_mode and self.K > 1:
            # Flip? Decided once per sample so all K views share one label.
            flip = np.random.random_sample() < 0.5
            if flip:
                yaw = -yaw
                roll = -roll

            views = []
            for k in range(self.K):
                v = crop_face(img)
                if flip:
                    v = v.transpose(Image.FLIP_LEFT_RIGHT)
                # fixed flip composition (see BIWI for the rationale)
                if self.flip_views and k >= self.K // 2:
                    v = v.transpose(Image.FLIP_LEFT_RIGHT)
                v = _augment_view(v)
                views.append(_mild_cutout(self.transform(v)))
            img = torch.stack(views, 0)                  # (K, 3, H, W)
        else:
            img = crop_face(img)

            if self.train_mode:
                # Flip?
                rnd = np.random.random_sample()
                if rnd < 0.5:
                    yaw = -yaw
                    roll = -roll
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)

                # Blur?
                rnd = np.random.random_sample()
                if rnd < 0.05:
                    img = img.filter(ImageFilter.BLUR)

            if self.transform is not None:
                img = self.transform(img)

        # Get target tensors

        # Inputs are in degrees, convert to rad.
        yaw = yaw * np.pi / 180.0  # similar to azimuth / az
        pitch = pitch * np.pi / 180.0  # similar to theta / th
        roll = roll * np.pi / 180.0  # similat elevation / el

        R = utils.get_R(pitch, yaw, roll)

        return img, torch.FloatTensor(R), [], self.X_train[index]

    def __len__(self):
        # 122,450
        return self.length


class Pose_DAD3DHeads(Dataset):
    """DAD-3DHeads with optional K-view augmentation (route 1 consistency training).

    Same contract as ``BIWI`` / ``Pose_300W_LP``: ``K == 1`` keeps the original
    behaviour, ``K > 1`` (training only) returns ``(K, 3, H, W)``.

    The bbox padding ``ad`` is resampled for every view (it is one of the
    geometric augmentations of this dataset), while the horizontal flip is
    decided once per sample and shared by all views so that the K views keep a
    single ground-truth rotation. The image and bbox are read once per sample.
    """

    # Head pose from DAD-3DHeads dataset
    def __init__(self, data_dir, filename_path, transform, image_mode='RGB', train_mode=True, K=1,
                 flip_views=False):
        self.data_dir = data_dir
        self.transform = transform
        
        d = np.load(filename_path)  # DAD_train.npz / DAD_val.npz / DAD_test.npz
        x_data = d['image'].tolist()  # string list
        y_data = d['pose']  # numpy array
        bbox_data = d['bbox']  # numpy array

        self.X_train = x_data
        self.y_train = y_data
        self.bboxes = bbox_data
        self.image_mode = image_mode
        self.train_mode = train_mode
        self.K = int(K)
        self.flip_views = bool(flip_views)
        self.length = len(x_data)

        print("dataset samples:", self.length, "| views per sample:", self.K)

    def __getitem__(self, index):
        img = Image.open(self.X_train[index])  # the abs file path under datasets/DAD3DHeads/
        img = img.convert(self.image_mode)

        img_w, img_h = img.size
        [ori_x, ori_y, ori_w, ori_h] = self.bboxes[index]
        cx, cy = ori_x+ori_w/2, ori_y+ori_h/2
        pad_len = (ori_w + ori_h) / 2.0  # hint 1: we want get a squared face bbox <<<------
        ad_base = 0.1

        def crop_face_old(image):
            if self.train_mode:
                ad = np.random.random_sample() * 0.1 + ad_base  # for the DAD3DHeads train-set (a changed ad)
            else:
                ad = 0.05 + ad_base  # for the DAD3DHeads val-set (an unchanged ad)
            nx_min = max(int(cx - (0.5 + ad) * pad_len), 0)
            nx_max = min(int(cx + (0.5 + ad) * pad_len), img_w - 1)
            ny_min = max(int(cy - (0.5 + ad) * pad_len), 0)  # hint 2: may give more area above top face <<<------
            ny_max = min(int(cy + (0.5 + ad) * pad_len), img_h - 1)
            return image.crop((nx_min, ny_min, nx_max, ny_max))  # this may not be a squared bbox!!!

        def crop_face(img_ori):
            if self.train_mode:
                ad = np.random.random_sample() * 0.1 + ad_base  # for the DAD3DHeads train-set (a changed ad)
            else:
                ad = 0.05 + ad_base  # for the DAD3DHeads val-set (an unchanged ad)
            new_x_min = max(int(cx - (0.5 + ad) * pad_len), 0)
            new_x_max = min(int(cx + (0.5 + ad) * pad_len), img_w - 1)
            new_y_min = max(int(cy - (0.5 + ad) * pad_len), 0)  # hint 2: may give more area above top face <<<------
            new_y_max = min(int(cy + (0.5 + ad) * pad_len), img_h - 1)

            # hint 3: we do not want to change the face shape very much <<<------
            left, top, right, bottom = new_x_min, new_y_min, new_x_max, new_y_max
            temph, tempw = bottom - top, right - left  
            if temph > tempw: pad_top, pad_bottom, pad_left, pad_right = 0, 0, int((temph-tempw)/2), int((temph-tempw)/2)
            else: pad_top, pad_bottom, pad_left, pad_right = int((tempw-temph)/2), int((tempw-temph)/2), 0, 0   
            
            if left-pad_left < 0: new_x_min, new_left = 0, abs(left-pad_left)
            else: new_x_min, new_left = left-pad_left, 0
            
            if top-pad_top < 0: new_y_min, new_top = 0, abs(top-pad_top)
            else: new_y_min, new_top = top-pad_top, 0
            
            if right+pad_right > img_w-1: new_x_max, new_right = img_w-1, right+pad_right-img_w+1
            else: new_x_max, new_right = right+pad_right, 0
            
            if bottom+pad_bottom > img_h-1: new_y_max, new_bottom = img_h-1, bottom+pad_bottom-img_h+1
            else: new_y_max, new_bottom = bottom+pad_bottom, 0

            img_crop = img_ori.crop((new_x_min, new_y_min, new_x_max, new_y_max))

            width, height = img_crop.size
            new_width = width + new_right + new_left
            new_height = height + new_top + new_bottom
            img_padded = Image.new(img_crop.mode, (new_width, new_height), (0, 0, 0))
            img_padded.paste(img_crop, (new_left, new_top))    
            img_padded = img_padded.resize([224, 224])

            return img_padded
            
        roll = self.y_train[index][2]/180*np.pi
        yaw = self.y_train[index][0]/180*np.pi
        pitch = self.y_train[index][1]/180*np.pi

        if self.train_mode and self.K > 1:
            # Flip? Decided once per sample so all K views share one label.
            flip = np.random.random_sample() < 0.5
            if flip:
                yaw = -yaw
                roll = -roll

            views = []
            for k in range(self.K):
                v = crop_face(img)
                if flip:
                    v = v.transpose(Image.FLIP_LEFT_RIGHT)
                # fixed flip composition (see BIWI for the rationale)
                if self.flip_views and k >= self.K // 2:
                    v = v.transpose(Image.FLIP_LEFT_RIGHT)
                v = _augment_view(v)
                views.append(_mild_cutout(self.transform(v)))
            img = torch.stack(views, 0)                  # (K, 3, H, W)
        else:
            img = crop_face(img)

            if self.train_mode:
                # Flip?
                rnd = np.random.random_sample()
                if rnd < 0.5:
                    yaw = -yaw
                    roll = -roll
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)

                # Blur?
                rnd = np.random.random_sample()
                if rnd < 0.05:
                    img = img.filter(ImageFilter.BLUR)

            if self.transform is not None:
                img = self.transform(img)

        R = utils.get_R(pitch, yaw, roll)

        # Get target tensors
        cont_labels = torch.FloatTensor([yaw, pitch, roll])
        return img, torch.FloatTensor(R), cont_labels, self.X_train[index]

    def __len__(self):
        # 37840 / 4312 / 2746
        return self.length


class Pose_AGORA_CMU(Dataset):
    # Head pose from AGORA or CMU dataset
    def __init__(self, data_dir, filename_path, transform, image_mode='RGB'):
        self.data_dir = data_dir
        self.transform = transform

        with open(filename_path) as f:
            lines = f.read().splitlines()
        filename_list, pose_list = [], []
        for line in lines:
            line = line.strip()
            [filename, pitch, yaw, roll] = line.split(" ")
            filename_list.append(os.path.join(self.data_dir, filename))
            pose_list.append([float(pitch), float(yaw), float(roll)])

        self.X_train = filename_list
        self.y_train = pose_list
        self.image_mode = image_mode
        self.length = len(filename_list)

        print("dataset samples:", self.length)

    def __getitem__(self, index):
        img = Image.open(self.X_train[index])
        img = img.convert(self.image_mode)
        pose = self.y_train[index]
        
        [pitch, yaw, roll] = pose
        # We get the pose in radians, not degrees
        pitch = pitch * np.pi / 180
        yaw = yaw * np.pi / 180
        roll = roll * np.pi / 180

        # Flip?
        rnd = np.random.random_sample()
        if rnd < 0.5:
            yaw = -yaw
            roll = -roll
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        # Blur?
        rnd = np.random.random_sample()
        if rnd < 0.05:
            img = img.filter(ImageFilter.BLUR)

        # Get target tensors
        R = utils.get_R(pitch, yaw, roll)#+ noise
        
        labels = torch.FloatTensor([yaw, pitch, roll])
        
        if self.transform is not None:
            img = self.transform(img)

        return img, torch.FloatTensor(R), labels, self.X_train[index]

    def __len__(self):
        return self.length


def getDataset(dataset, data_dir, filename_list, transformations, train_mode = True, K = 1,
               flip_views = False, ipdf_adj = False, voc_train = False):
    if dataset == '300W_LP':
        pose_dataset = Pose_300W_LP(data_dir, filename_list, transformations,
                                     train_mode = train_mode, K = K, flip_views = flip_views)
    elif dataset == 'AFLW2000':
        pose_dataset = AFLW2000(data_dir, filename_list, transformations)

    elif dataset == 'BIWI':
        pose_dataset = BIWI(data_dir, filename_list, transformations, train_mode = train_mode, K = K,
                            flip_views = flip_views)

    elif dataset == 'DAD3DHeads':
        pose_dataset = Pose_DAD3DHeads(data_dir, filename_list, transformations, train_mode = train_mode,
                                       K = K, flip_views = flip_views)

    elif dataset in ('Pascal3D', 'Pascal3DPlus'):
        # imported lazily: datasets_pascal imports the augmentation helpers above,
        # so a top-level import here would be circular
        from src.datasets_pascal import Pascal3DPlus
        pose_dataset = Pascal3DPlus(data_dir, filename_list, transformations, train_mode = train_mode,
                                    K = K, flip_views = flip_views, ipdf_adj = ipdf_adj,
                                    voc_train = voc_train)

    elif dataset == 'CMU' or dataset == 'AGORA':
        pose_dataset = Pose_AGORA_CMU(data_dir, filename_list, transformations)
        
    else:
        raise NameError('Error: not a valid dataset name')

    if K != 1 and getattr(pose_dataset, 'K', 1) == 1:
        raise NotImplementedError(
            f'K={K} multi-view augmentation is not implemented for {dataset} '
            f'(available: BIWI, Pose_300W_LP, Pose_DAD3DHeads, Pascal3D)')

    return pose_dataset
