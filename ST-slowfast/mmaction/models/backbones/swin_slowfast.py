# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmaction.registry import MODELS
from mmaction.registry import MODELS as ACTION_MODELS

@MODELS.register_module()
class SwinSlowFast(BaseModule):
    """Swin-based SlowFast backbone.
    
    This module uses SwinTransformer3D for both slow and fast pathways,
    and fuses their output by channel-wise concatenation.

    Args:
        slow_pathway (dict): Config for the slow pathway backbone.
        fast_pathway (dict): Config for the fast pathway backbone.
        resample_rate (int): Temporal stride between input frames. Default: 8.
        speed_ratio (int): Speed ratio of fast/slow pathways. Default: 8.
    """

    def __init__(self,
                 slow_pathway: dict,
                 fast_pathway: dict,
                 resample_rate: int = 8,
                 speed_ratio: int = 8) -> None:
        super().__init__()
        self.resample_rate = resample_rate
        self.speed_ratio = speed_ratio

        # Build two branches
        self.slow_path = ACTION_MODELS.build(slow_pathway)
        self.fast_path = ACTION_MODELS.build(fast_pathway)
    def forward(self, x):
        x_slow = x[:, :, ::self.resample_rate, :, :]
        x_fast = x[:, :, ::(self.resample_rate // self.speed_ratio), :, :]

        feat_slow = self.slow_path(x_slow)
        feat_fast = self.fast_path(x_fast)

        # 保证时间维一致（例如 [B, C, 2, H, W]）
        if feat_slow.shape[2] != feat_fast.shape[2]:
            # 简单对 fast 的时间维做 average pooling
            diff = feat_fast.shape[2] - feat_slow.shape[2]
            if diff > 0:
                feat_fast = F.adaptive_avg_pool3d(feat_fast, (feat_slow.shape[2], feat_slow.shape[3], feat_slow.shape[4]))

        out = torch.cat((feat_slow, feat_fast), dim=1)
        return out

