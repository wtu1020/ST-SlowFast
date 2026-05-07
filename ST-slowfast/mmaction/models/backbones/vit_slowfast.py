# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmaction.registry import MODELS
import torch.nn.functional as F


@MODELS.register_module()
class ViTSlowFast(BaseModule):
    """ViT-SlowFast backbone.

    Args:
        slow_pathway (dict): Config for slow branch (VisionTransformer).
        fast_pathway (dict): Config for fast branch (VisionTransformer).
        speed_ratio (int): Ratio of temporal stride between fast and slow.
        channel_ratio (int): Ratio of channels between fast and slow.
        fusion_kernel (int): Temporal kernel size for fusion conv.
    """

    def __init__(self,
                 slow_pathway,
                 fast_pathway,
                 speed_ratio=8,
                 channel_ratio=8,
                 fusion_kernel=5,
                 **kwargs):
        super().__init__()

        self.speed_ratio = speed_ratio
        self.channel_ratio = channel_ratio

        self.slow_path = MODELS.build(slow_pathway)
        self.fast_path = MODELS.build(fast_pathway)

        # Ensure both ViT return 5D features
        slow_dim = self.slow_path.embed_dims
        fast_dim = self.fast_path.embed_dims

        self.fusion_conv = nn.Conv3d(
            fast_dim,
            slow_dim,
            kernel_size=(fusion_kernel, 1, 1),
            stride=(fusion_kernel, 1, 1),
            padding=(fusion_kernel // 2, 0, 0)
        )

    def forward(self, x):
        """Forward function.

        Args:
            x (Tensor): Input tensor of shape (B, C, T, H, W)

        Returns:
            tuple[Tensor]: Slow and fast features.
        """
        x_fast = x
        x_slow = x[:, :, ::self.speed_ratio, :, :]

        feat_fast = self.fast_path(x_fast)
        feat_slow = self.slow_path(x_slow)

        if feat_fast.ndim != 5 or feat_slow.ndim != 5:
            raise RuntimeError(
                'ViT output must be 5D tensor [B, C, T, H, W]. '
                'Set `return_feat_map=True` in VisionTransformer config.'
            )

        # 融合前先调整 feat_fast 的尺寸
        fused_fast = self.fusion_conv(feat_fast)
        # 使用 feat_slow 的空间尺寸 (T, H, W) 来插值调整
        fused_fast = F.interpolate(
            fused_fast,
            size=feat_slow.shape[2:],  # (T, H, W)
            mode='nearest'  # 或者 'trilinear'，但记得加 align_corners=True
        )

        feat_slow = feat_slow + fused_fast

        return (feat_slow, feat_fast)
