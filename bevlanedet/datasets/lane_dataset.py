import copy

from torch.utils.data import Dataset

from mmdet.registry import TRANSFORMS


class Compose:
    """Compose multiple transforms sequentially."""

    def __init__(self, transforms):
        self.transforms = []

        for transform in transforms or []:
            if isinstance(transform, dict):
                transform = TRANSFORMS.build(transform)
                if not callable(transform):
                    raise TypeError(f"transform should be a callable object, "
                                    f"but got {type(transform)}")
                self.transforms.append(transform)
            elif callable(transform):
                self.transforms.append(transform)
            else:
                raise TypeError(f"transform must be a callable object or dict, "
                                f"but got {type(transform)}")

    def __call__(self, data):
        for t in self.transforms:
            data = t(data)
            if data is None:
                return None
        return data

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += f'\n    {t}'
        format_string += '\n)'
        return format_string


class LaneDataset(Dataset):
    """Common part of the lane datasets: subclasses implement
    ``load_data_list``, which returns one info dict per sample.

    ``lazy_init`` is accepted for compatibility with mmengine dataset configs;
    annotations are always loaded at construction.
    """

    def __init__(self, data_root, pipeline, lazy_init=False):
        self._metainfo = {}
        self.data_root = data_root
        self.pipeline = Compose(pipeline)
        self.data_list = self.load_data_list()

    def load_data_list(self):
        raise NotImplementedError

    def full_init(self):
        """Annotations are loaded in ``__init__``; kept for the mmengine API."""

    def __len__(self):
        return len(self.data_list)

    @property
    def metainfo(self):
        return copy.deepcopy(self._metainfo)

    def get_data_info(self, idx):
        data_info = copy.deepcopy(self.data_list[idx])
        data_info['sample_idx'] = idx if idx >= 0 else len(self) + idx
        return data_info

    def prepare_data(self, idx):
        return self.pipeline(self.get_data_info(idx))

    def __getitem__(self, idx):
        data = self.prepare_data(idx)
        if data is None:
            raise ValueError("data cannot be None, check data pipeline.")
        return data
