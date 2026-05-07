import torch
import torch.nn as nn
from mmaction.registry import MODELS
from .i3d_head import I3DHead

@MODELS.register_module()
class I3DMLPHead(I3DHead):
    """I3D-like head with an extra MLP projection before classification."""
    def __init__(self,
                 num_classes,
                 in_channels=2048,
                 hidden_channels=4096,
                 activation='ReLU',
                 **kwargs):
        super().__init__(num_classes=num_classes,
                         in_channels=in_channels,
                         **kwargs)

        act = getattr(nn, activation) if isinstance(activation, str) else activation
        self.proj = nn.Sequential(
            nn.Linear(in_channels, hidden_channels, bias=True),
            act(inplace=True) if activation in ('ReLU', 'LeakyReLU') else act(),
            nn.Dropout(p=self.dropout_ratio) if self.dropout_ratio > 0 else nn.Identity(),
            nn.Linear(hidden_channels, num_classes, bias=True)
        )

        # 覆盖父类的 fc_cls，不再用父类的线性层
        self.fc_cls = None

    def forward(self, x, num_segs=1, **kwargs):
        # x: (N, C, T, H, W)
        if self.spatial_type == 'avg':
            x = self.avg_pool(x)
            x = x.flatten(1)
        else:
            x = x.flatten(1)

        # 平均 clip / segment（与 I3DHead 保持一致）
        if self.dropout is not None:
            x = self.dropout(x)

        cls_score = self.proj(x)  # 使用 MLP 投影+分类
        return cls_score
