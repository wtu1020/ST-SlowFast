import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmaction.registry import MODELS

@MODELS.register_module()
class MobileNetSlowFast(BaseModule):

    def __init__(self,
                 slow_cfg,
                 fast_cfg,
                 fusion_kernel=(5, 1, 1),
                 fusion_stride=(8, 1, 1),
                 out_channels=1280):
        super().__init__()

        self.slow_net = MODELS.build(slow_cfg)
        self.fast_net = MODELS.build(fast_cfg)

        self.fusion = nn.Conv3d(
            in_channels=fast_cfg.get('out_channels', 1280),
            out_channels=out_channels,
            kernel_size=fusion_kernel,
            stride=fusion_stride,
            padding=(fusion_kernel[0] // 2, 0, 0))

        self.out_channels = out_channels

    def forward(self, x):
        # x: Tensor of shape [B, C, T, H, W]
        # 构造 slow/fast 分支输入
        alpha = 8  # slow:fast ratio
        fast_input = x
        slow_input = x[:, :, ::alpha, :, :]  # 每 alpha 帧采样一帧

        B, C, T, H, W = slow_input.shape

        slow_input = slow_input.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        fast_input = fast_input.permute(0, 2, 1, 3, 4).reshape(B * fast_input.shape[2], C, H, W)

        slow_feat = self.slow_net(slow_input)
        fast_feat = self.fast_net(fast_input)

        _, C1, H1, W1 = slow_feat.shape
        T_slow = T
        T_fast = fast_input.shape[0] // B

        slow_feat = slow_feat.view(B, T_slow, C1, H1, W1).permute(0, 2, 1, 3, 4)
        fast_feat = fast_feat.view(B, T_fast, C1, H1, W1).permute(0, 2, 1, 3, 4)

        fused = slow_feat + self.fusion(fast_feat)
        return fused

