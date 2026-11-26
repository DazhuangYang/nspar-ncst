# Modified for the NSPAR-NCST RGB-D pipeline. See THIRD_PARTY_NOTICES.md for NICE-SLAM attribution.
import os
import torch
from colorama import Style


class SLogger(object):
    def __init__(self, cfg, slam):
        self.output = slam.output
        self.ckptsdir = os.path.join(self.output, 'ckpts')

        self.est_c2w_list = slam.est_c2w_list
        self.shared_decoder = slam.shared_decoder
        self.date_path = slam.date_path
        self.color_list = ['BLACK', 'RED', 'GREEN', 'YELLOW', 'BLUE', 'MAGENTA', 'CYAN', 'WHITE']

    def log(self, idx, keyframe_list, selected_keyframes = None):
        path = os.path.join(self.ckptsdir, 'ckpt_{:05d}.tar'.format(idx))
        torch.save({
            'idx': idx,

            'est_c2w_list': self.est_c2w_list,
            'shared_decoder': self.shared_decoder.state_dict(),
            'keyframe_list': keyframe_list,
            'selected_keyframes': selected_keyframes
            }, path, _use_new_zipfile_serialization=False)

        print('Checkpoint saved to {}'.format(path))

    def lprint(self, in_string, color = None):
        with open(self.date_path, "a") as f:
            if color is None:
                print(in_string)
                print(f'{in_string}<br />', file=f)
            else:
                print(color, in_string, Style.RESET_ALL)
                color = self.color_list[int(color[3])]
                print(f'<font color={color}>{in_string}</font><br />', file=f)
