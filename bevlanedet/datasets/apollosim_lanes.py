import json
from os import path as osp

from mmdet.registry import DATASETS

from .lane_dataset import LaneDataset


@DATASETS.register_module()
class ApolloSimDataset(LaneDataset):
    """ApolloSim 3D lanes. ``ann_file`` is a JSON-lines split file
    (e.g. ``data_splits/standard/train.json``) relative to ``data_root``."""

    def __init__(self, data_root, ann_file, pipeline, lazy_init=False):
        self.ann_file = osp.join(data_root, ann_file)
        if not osp.exists(self.ann_file):
            raise FileNotFoundError(f"{self.ann_file} does not exist")
        super().__init__(data_root, pipeline, lazy_init)

    def load_data_list(self):
        data_infos = []
        with open(self.ann_file, 'r') as infile:
            for line in infile:
                info_dict = json.loads(line)
                info_dict['img_path'] = osp.join(self.data_root, info_dict['raw_file'])
                data_infos.append(info_dict)
        return data_infos
