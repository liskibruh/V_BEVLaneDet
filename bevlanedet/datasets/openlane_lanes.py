import json
import os

from tqdm import tqdm

from mmengine.logging import MMLogger
from mmdet.registry import DATASETS

from .lane_dataset import LaneDataset

logger = MMLogger.get_instance(name='mmengine', log_level='INFO')


@DATASETS.register_module()
class OpenLaneDataset(LaneDataset):
    """OpenLane 3D lanes. ``ann_dir`` (relative to ``data_root``) holds one
    folder of per-frame JSON annotations per segment; at most
    ``MAX_SAMPLES_PER_SEGMENT`` files are loaded from each segment."""

    MAX_SAMPLES_PER_SEGMENT = 100000

    def __init__(self, data_root, ann_dir, pipeline, lazy_init=False):
        self.ann_dir = os.path.join(data_root, ann_dir)
        if not os.path.exists(self.ann_dir):
            raise FileNotFoundError(f"{self.ann_dir} does not exist")
        super().__init__(data_root, pipeline, lazy_init)

    def load_data_list(self):
        data_infos = []

        for i, segment in enumerate(os.listdir(self.ann_dir)):
            segment_pth = os.path.join(self.ann_dir, segment)
            segment_files = os.listdir(segment_pth)

            for count, seg_file in enumerate(tqdm(
                    segment_files, desc=f"Loading JSONs from segment no. {i+1} [{segment}] ",
                    unit="file", total=len(segment_files))):
                if count >= self.MAX_SAMPLES_PER_SEGMENT:
                    break
                if not seg_file.endswith('.json'):
                    raise ValueError(f"Expected a .json annotation file, but got {seg_file}")

                with open(os.path.join(segment_pth, seg_file), 'r') as infile:
                    info_dict = json.load(infile)
                info_dict['raw_file'] = info_dict.pop('file_path')
                info_dict['img_path'] = os.path.join(self.data_root, "images", info_dict['raw_file'])
                data_infos.append(info_dict)

        logger.info(f"Loaded annotations for total of {len(data_infos)} samples")
        return data_infos
