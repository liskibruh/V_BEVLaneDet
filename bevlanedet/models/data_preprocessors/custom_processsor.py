import torch

from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmdet.registry import MODELS


@MODELS.register_module()
class CustomDataPreprocessor(DetDataPreprocessor):

    def forward(self, data, training=False):
        data = self.cast_data(data)

        inputs = data["inputs"]
        assert isinstance(inputs, dict), (
            "Expected inputs to be a dict containing 'img' "
            "and the voxel projection tensors."
        )
        assert "img" in inputs

        img = inputs["img"]
        
        voxel_proj_idx = inputs.get("voxel_proj_index")
        voxel_valid_mask = inputs.get("voxel_valid_mask")

        if isinstance(voxel_proj_idx, (list, tuple)):
            voxel_proj_idx = torch.stack(voxel_proj_idx, dim=0)

        if isinstance(voxel_valid_mask, (list, tuple)):
            voxel_valid_mask = torch.stack(voxel_valid_mask, dim=0)

        processed = super().forward(
            {
                "inputs": img,
                "data_samples": data.get("data_samples"),
            },
            training=training,
        )

        processed_inputs = {
            "img": processed["inputs"],
        }

        if voxel_proj_idx is not None:
            processed_inputs["voxel_proj_index"] = voxel_proj_idx

        if voxel_valid_mask is not None:
            processed_inputs["voxel_valid_mask"] = voxel_valid_mask

        processed["inputs"] = processed_inputs

        return processed


VOXEL_CALIB_KEYS = (
    "voxel_calib_K",
    "voxel_calib_ground2cam",
    "voxel_calib_H_vc",
    "voxel_calib_feat_scale",
)


@MODELS.register_module()
class CustomDataPreprocessorCalib(CustomDataPreprocessor):
    """``CustomDataPreprocessor`` that also batches the voxel calibration.

    The ``voxel_calib_*`` inputs packed by ``PackLaneDataVoxCalib`` are
    stacked into float32 tensors on the model's device:
    K (B, 3, 3), ground2cam (B, 3, 4), H_vc (B, 3, 3), feat_scale (B, 2).
    """

    def forward(self, data, training=False):
        # Pop the calibration before delegating, so the parent does exactly
        # the same work as for CustomDataPreprocessor (no extra cast_data pass
        # over data_samples, which costs several ms), then move only the small
        # calibration tensors.
        inputs = dict(data["inputs"])
        calib = {}
        for key in VOXEL_CALIB_KEYS:
            value = inputs.pop(key, None)
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                value = torch.stack(value, dim=0)
            calib[key] = value

        processed = super().forward(
            {**data, "inputs": inputs},
            training=training,
        )

        calib = self.cast_data(calib)
        processed["inputs"].update(
            {k: v.to(dtype=torch.float32) for k, v in calib.items()})

        return processed