from typing import Tuple

import torch
from torch import nn, Tensor
from mmengine.model.weight_init import normal_init
from mmaction.registry import MODELS
from mmaction.utils import ConfigType
from .base import BaseHead


class ConViTBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        """
        ConViT Block with depthwise convolution and Transformer.
        """
        super(ConViTBlock, self).__init__()
        self.conv = nn.Conv3d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=dropout
            ),
            num_layers=1
        )
        self.norm2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.conv(x)
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 3, 4, 1).contiguous().view(B * T * H * W, C)
        x = self.norm1(x)
        x = self.transformer_encoder(x)
        x = self.norm2(x)
        x = self.mlp(x)
        x = x.view(B, T, H, W, C).permute(0, 4, 1, 2, 3).contiguous()
        return x

def compute_giou(pred_boxes, target_boxes):
    """
    计算预测边界框和真实边界框之间的 GIoU。

    Args:
        pred_boxes (Tensor): 预测边界框，形状为 (N, 4)，格式为 (x1, y1, x2, y2)。
        target_boxes (Tensor): 真实边界框，形状为 (N, 4)，格式为 (x1, y1, x2, y2)。

    Returns:
        Tensor: GIoU，形状为 (N,)。
    """
    # 计算交集
    inter_x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])

    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    # 计算预测框和真实框的面积
    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
    target_area = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0) * (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=0)

    # 计算并集
    union_area = pred_area + target_area - inter_area

    # 计算 IoU
    iou = inter_area / (union_area + 1e-7)

    # 计算包围框
    enc_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
    enc_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
    enc_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
    enc_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])

    enc_area = (enc_x2 - enc_x1).clamp(min=0) * (enc_y2 - enc_y1).clamp(min=0)

    giou = iou - (enc_area - union_area) / (enc_area + 1e-7)

    return giou

class WeightedGIoULoss(nn.Module):
    def __init__(self, alpha=0.25, beta=1.0, gamma=2.0):
        super(WeightedGIoULoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, cls_score, labels, pred_boxes, target_boxes):
        bce_loss = self.bce_loss(cls_score, labels)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        focal_loss = focal_loss.mean()

        giou = compute_giou(pred_boxes, target_boxes)
        giou_loss = (1 - giou).mean()

        return self.alpha * focal_loss + self.beta * giou_loss


@MODELS.register_module()
class SlowFastHead(BaseHead):
    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 loss_cls: ConfigType = dict(type='CrossEntropyLoss'),
                 spatial_type: str = 'avg',
                 dropout_ratio: float = 0.8,
                 init_std: float = 0.01,
                 **kwargs) -> None:

        super().__init__(num_classes, in_channels, loss_cls, **kwargs)
        self.spatial_type = spatial_type
        self.dropout_ratio = dropout_ratio
        self.init_std = init_std

        # 假设 Slow 通道数 = 2048，Fast 通道数 = 256，总计 2304
        # 所以让 spatial_att 的 in_channels/out_channels=2304
        self.spatial_att = nn.Conv3d(2304, 2304, kernel_size=1)

        if self.dropout_ratio != 0:
            self.dropout = nn.Dropout(p=self.dropout_ratio)
        else:
            self.dropout = None

        # 预测头同样要接受 2304 通道
        self.fc_cls = nn.Sequential(
            nn.Linear(2304, 2304 * 2),
            nn.ReLU(),
            nn.Linear(2304 * 2, num_classes)
        )

        if self.spatial_type == 'avg':
            self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        else:
            self.avg_pool = None

    def init_weights(self) -> None:
        normal_init(self.fc_cls, std=self.init_std)

    def forward(self, x: Tuple[Tensor], **kwargs) -> Tensor:
        x_slow, x_fast = x
        # 分别对 slow/fast 特征进行全局池化
        x_slow = self.avg_pool(x_slow)  # (B, 2048, 1, 1, 1)
        x_fast = self.avg_pool(x_fast)  # (B, 256, 1, 1, 1)

        # 先拼接 slow/fast 特征，通道数变成 2304
        x = torch.cat((x_fast, x_slow), dim=1)  # (B, 2304, 1, 1, 1)

        # spatial_att 要求输入=2304 通道
        x = self.spatial_att(x)  # (B, 2304, 1, 1, 1)

        # dropout
        if self.dropout is not None:
            x = self.dropout(x)

        # 全连接分类
        x = x.view(x.size(0), -1)  # 展平
        cls_score = self.fc_cls(x)
        return cls_score


