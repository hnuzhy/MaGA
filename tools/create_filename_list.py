## Amir Shahroudy  
# https://github.com/shahroudy

import os
import sys
import argparse
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src import utils

########################################################################################################
# python tools/create_filename_list.py --root_dir datasets/300W_LP --thre 99
# 122415 files listed! 35 files had out-of-range values and kept out of the list!
# python tools/create_filename_list.py --root_dir datasets/AFLW2000 --thre 99
# 1969 files listed! 31 files had out-of-range values and kept out of the list!

# python tools/create_filename_list.py --root_dir datasets/300W_LP --thre 90 --filename filesV2.txt
# 122380 files listed! 70 files had out-of-range values and kept out of the list!
# python tools/create_filename_list.py --root_dir datasets/AFLW2000 --thre 90 --filename filesV2.txt
# 1964 files listed! 36 files had out-of-range values and kept out of the list!
########################################################################################################

def parse_args():
    """Parse input arguments."""
    parser = argparse.ArgumentParser(
        description='Create filenames list txt file from datasets root dir. For head pose analysis.')
    parser.add_argument('--root_dir = ', dest='root_dir', help='root directory of the datasets files', default='./datasets/300W_LP', type=str)
    parser.add_argument('--filename', dest='filename', help='Output filename.', default='files.txt', type=str)
    parser.add_argument('--thre', dest='thre', help='Degree threshold of the upper bound for filtering euler pose', default=99, type=float)
    args = parser.parse_args()

    return args


if __name__ == '__main__':
    args = parse_args()

    os.chdir(args.root_dir)

    file_counter = 0
    rej_counter = 0
    outfile = open(args.filename, 'w')

    for root, dirs, files in os.walk('.'): 
        for f in files: 
            if f[-4:] == '.jpg': 
                mat_path = os.path.join(root, f.replace('.jpg', '.mat'))
                # We get the pose in radians
                pose = utils.get_ypr_from_mat(mat_path)
                # And convert to degrees.
                pitch = pose[0] * 180 / np.pi
                yaw = pose[1] * 180 / np.pi
                roll = pose[2] * 180 / np.pi

                if abs(pitch) <= args.thre and abs(yaw) <= args.thre and abs(roll) <= args.thre:
                    if file_counter > 0:
                        outfile.write('\n')
                    outfile.write(root + '/' + f[:-4])
                    file_counter += 1
                else:
                   rej_counter += 1

    outfile.close()
    print(f'{file_counter} files listed! {rej_counter} files had out-of-range values and kept out of the list!')