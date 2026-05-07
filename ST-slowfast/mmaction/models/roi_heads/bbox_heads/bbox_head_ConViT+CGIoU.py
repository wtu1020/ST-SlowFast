from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from mmdet.models.task_modules.samplers import SamplingResult
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData
from packaging import version as pv
from torch import Tensor
from mmaction.structures.bbox import bbox_target
from mmaction.utils import InstanceList

# Resolve cross-entropy function to support multi-target in Torch < 1.10
if pv.parse(torch.__version__) < pv.parse('1.10'):

    def cross_entropy_loss(input, target, reduction='none'):
        input = input.log_softmax(dim=-1)  # Compute Log of Softmax
        loss = -(input * target).sum(dim=-1)  # Compute Loss manually
        if reduction.lower() == 'mean':
            return loss.mean()
        elif reduction.lower() == 'sum':
            return loss.sum()
        else:
            return loss
else:
    cross_entropy_loss = F.cross_entropy

# ConViT Block
import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class ConViTBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        """
        ConViT Block combines convolutional and transformer layers.

        Args:
            embed_dim (int): Dimensionality of the embeddings.
            num_heads (int): Number of attention heads.
            mlp_ratio (float): Ratio of mlp hidden dim to embed dim.
            dropout (float): Dropout rate.
        """
        super(ConViTBlock, self).__init__()
        # 深度可分离卷积
        self.conv = nn.Conv3d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # Transformer Encoder
        encoder_layer = TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout
        )
        self.transformer_encoder = TransformerEncoder(encoder_layer, num_layers=1)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        """
        Forward pass of ConViT Block.

        Args:
            x (Tensor): Input tensor of shape (B, C, T, H, W)

        Returns:
            Tensor: Output tensor of shape (B, C, T, H, W)
        """
        # 应用深度可分离卷积
        x = self.conv(x)  # (B, C, T, H, W)
        
        # 转换形状以适应 LayerNorm 和 Transformer
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 3, 4, 1).contiguous().view(B * T * H * W, C)  # (B*T*H*W, C)
        
        # LayerNorm 和 Transformer
        x = self.norm1(x)
        x = self.transformer_encoder(x)  # (B*T*H*W, C)
        x = self.norm2(x)
        x = self.mlp(x)  # (B*T*H*W, C)
        
        # 恢复原始形状
        x = x.view(B, T, H, W, C).permute(0, 4, 1, 2, 3).contiguous()  # (B, C, T, H, W)
        return x

# Weighted GIoU Loss
class WeightedGIoULoss(nn.Module):
    """
    加权 GIoU 损失，将 GIoU 损失根据分类置信度进行加权。

    Args:
        alpha (float): Focal Loss 的权重因子。
        beta (float): GIoU 损失的权重因子。
        gamma (float): Focal Loss 的调节因子。
    """
    def __init__(self, alpha=0.25, beta=1.0, gamma=2.0):
        super(WeightedGIoULoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, cls_score, labels, pred_boxes, target_boxes):
        """
        计算加权 GIoU 损失。

        Args:
            cls_score (Tensor): 分类分数，形状为 (N, num_classes)。
            labels (Tensor): 标签，形状为 (N, num_classes)。
            pred_boxes (Tensor): 预测边界框，形状为 (N, 4)。
            target_boxes (Tensor): 真实边界框，形状为 (N, 4)。

        Returns:
            Tensor: 加权 GIoU 损失。
        """
        # 计算 Focal Loss
        bce_loss = self.bce_loss(cls_score, labels)  # (N, num_classes)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        focal_loss = focal_loss.mean()

        # 计算 GIoU 损失
        giou = compute_giou(pred_boxes, target_boxes)  # (N,)
        giou_loss = 1 - giou  # (N,)
        giou_loss = giou_loss.mean()

        # 加权组合
        total_loss = self.alpha * focal_loss + self.beta * giou_loss
        return total_loss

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

# BBoxHeadAVA with ConViT and Weighted GIoU Loss
class BBoxHeadAVA(nn.Module):
    """BBoxHeadAVA with integrated ConViT (Convolutional Vision Transformer) module and Weighted GIoU Loss.

    Args:
        background_class (bool): Whether set class 0 as background class and ignore it when calculate loss.
        temporal_pool_type (str): The temporal pool type. Choices are ``avg`` or ``max``. Defaults to ``avg``.
        spatial_pool_type (str): The spatial pool type. Choices are ``avg`` or ``max``. Defaults to ``max``.
        in_channels (int): The number of input channels. Defaults to 2048.
        focal_gamma (float): The hyper-parameter gamma for Focal Loss. Defaults to 2.0.
        focal_alpha (float): The hyper-parameter alpha for Focal Loss. Defaults to 0.25.
        num_classes (int): The number of classes. Defaults to 81.
        dropout_ratio (float): Dropout ratio. Defaults to 0.5.
        dropout_before_pool (bool): Dropout before pooling. Defaults to True.
        topk (int or Tuple[int]): Parameter for evaluating Top-K accuracy. Defaults to (1, 5).
        multilabel (bool): Whether used for a multilabel task. Defaults to True.
        mlp_head (bool): Whether to use an MLP as the classification head. Defaults to False.
        use_convit (bool): Whether to use ConViT blocks. Defaults to False.
        convit_embed_dim (int): Embedding dimension for ConViT. Defaults to 2048.
        convit_num_heads (int): Number of attention heads for ConViT. Defaults to 8.
        convit_num_layers (int): Number of ConViT blocks. Defaults to 2.
        alpha (float): Focal Loss weight factor. Defaults to 0.25.
        beta (float): GIoU Loss weight factor. Defaults to 1.0.
        gamma (float): Focal Loss gamma parameter. Defaults to 2.0.
    """

    def __init__(
            self,
            background_class: bool,
            temporal_pool_type: str = 'avg',
            spatial_pool_type: str = 'max',
            in_channels: int = 2048,
            focal_gamma: float = 2.0,
            focal_alpha: float = 0.25,
            num_classes: int = 81,  # First class reserved (BBox as pos/neg)
            dropout_ratio: float = 0.5,
            dropout_before_pool: bool = True,
            topk: Union[int, Tuple[int]] = (1, 5),
            multilabel: bool = True,
            mlp_head: bool = False,
            use_convit: bool = False,
            convit_embed_dim: int = 2048,
            convit_num_heads: int = 8,
            convit_num_layers: int = 2,
            alpha: float = 0.25,
            beta: float = 1.0,
            gamma: float = 2.0
    ) -> None:
        super(BBoxHeadAVA, self).__init__()
        assert temporal_pool_type in ['max', 'avg']
        assert spatial_pool_type in ['max', 'avg']
        self.temporal_pool_type = temporal_pool_type
        self.spatial_pool_type = spatial_pool_type

        self.in_channels = in_channels
        self.num_classes = num_classes

        self.dropout_ratio = dropout_ratio
        self.dropout_before_pool = dropout_before_pool

        self.multilabel = multilabel

        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha

        self.background_class = background_class

        # Handle topk parameter
        if topk is None:
            self.topk = ()
        elif isinstance(topk, int):
            self.topk = (topk, )
        elif isinstance(topk, tuple):
            assert all([isinstance(k, int) for k in topk])
            self.topk = topk
        else:
            raise TypeError('topk should be int or tuple[int], '
                            f'but get {type(topk)}')
        # Class 0 is ignored when calculating accuracy,
        # so topk cannot be equal to num_classes.
        assert all([k < num_classes for k in self.topk])

        # Feature Extraction with optional ConViT blocks
        self.use_convit = use_convit
        if self.use_convit:
            self.convit_blocks = nn.Sequential(
                *[ConViTBlock(embed_dim=convit_embed_dim, num_heads=convit_num_heads) for _ in range(convit_num_layers)]
            )

        # Pooling layers
        if self.temporal_pool_type == 'avg':
            self.temporal_pool = nn.AdaptiveAvgPool3d((1, None, None))
        else:
            self.temporal_pool = nn.AdaptiveMaxPool3d((1, None, None))
        if self.spatial_pool_type == 'avg':
            self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))
        else:
            self.spatial_pool = nn.AdaptiveMaxPool3d((None, 1, 1))

        # Dropout
        if dropout_ratio > 0:
            self.dropout = nn.Dropout(dropout_ratio)

        # Classification head
        if mlp_head:
            self.fc_cls = nn.Sequential(
                nn.Linear(in_channels, in_channels),
                nn.ReLU(),
                nn.Linear(in_channels, num_classes)
            )
        else:
            self.fc_cls = nn.Linear(in_channels, num_classes)

        # Weighted GIoU Loss
        self.weighted_giou_loss = WeightedGIoULoss(alpha=alpha, beta=beta, gamma=gamma)

    def init_weights(self) -> None:
        """Initialize the classification head."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: Tensor) -> Tensor:
        """Computes the classification logits given ROI features."""
        if self.dropout_before_pool and self.dropout_ratio > 0:
            x = self.dropout(x)

        if self.use_convit:
            # 直接传递 5D 张量给 ConViTBlock
            x = self.convit_blocks(x)  # (B, C, T, H, W)

        # 继续池化
        x = self.temporal_pool(x)  # (B, C, 1, H, W)
        x = self.spatial_pool(x)   # (B, C, 1, 1, 1)

        if not self.dropout_before_pool and self.dropout_ratio > 0:
            x = self.dropout(x)

        x = x.view(x.size(0), -1)  # (B, C)
        cls_score = self.fc_cls(x)  # (B, num_classes)
        return cls_score


    @staticmethod
    def get_targets(sampling_results: List[SamplingResult],
                    rcnn_train_cfg: ConfigDict) -> tuple:
        pos_proposals = [res.pos_priors for res in sampling_results]
        neg_proposals = [res.neg_priors for res in sampling_results]
        pos_gt_labels = [res.pos_gt_labels for res in sampling_results]
        cls_targets = bbox_target(pos_proposals, neg_proposals, pos_gt_labels,
                                  rcnn_train_cfg)
        return cls_targets

    @staticmethod
    def get_recall_prec(pred_vec: Tensor, target_vec: Tensor) -> tuple:
        """Computes the Recall/Precision for both multi-label and single label scenarios.

        Note that the computation calculates the micro average.

        Note, that in both cases, the concept of correct/incorrect is the same.
        Args:
            pred_vec (tensor[N x C]): each element is either 0 or 1
            target_vec (tensor[N x C]): each element is either 0 or 1 - for
                single label it is expected that only one element is on (1)
                although this is not enforced.
        """
        correct = pred_vec & target_vec
        recall = correct.sum(1) / target_vec.sum(1).float()  # Enforce Float
        prec = correct.sum(1) / (pred_vec.sum(1) + 1e-6)
        return recall.mean(), prec.mean()

    @staticmethod
    def topk_to_matrix(probs: Tensor, k: int) -> Tensor:
        """Converts top-k to binary matrix."""
        topk_labels = probs.topk(k, 1, True, True)[1]
        topk_matrix = probs.new_full(probs.size(), 0, dtype=torch.bool)
        topk_matrix.scatter_(1, topk_labels, 1)
        return topk_matrix

    def topk_accuracy(self,
                      pred: Tensor,
                      target: Tensor,
                      thr: float = 0.5) -> tuple:
        """Computes the Top-K Accuracies for both single and multi-label scenarios."""
        # Define Target vector:
        target_bool = target > 0.5

        # Branch on Multilabel for computing output classification
        if self.multilabel:
            pred = pred.sigmoid()
        else:
            pred = pred.softmax(dim=1)

        # Compute at threshold (K=1 for single)
        if self.multilabel:
            pred_bool = pred > thr
        else:
            pred_bool = self.topk_to_matrix(pred, 1)
        recall_thr, prec_thr = self.get_recall_prec(pred_bool, target_bool)

        # Compute at various K
        recalls_k, precs_k = [], []
        for k in self.topk:
            pred_bool = self.topk_to_matrix(pred, k)
            recall, prec = self.get_recall_prec(pred_bool, target_bool)
            recalls_k.append(recall)
            precs_k.append(prec)

        # Return all
        return recall_thr, prec_thr, recalls_k, precs_k

    def loss_and_target(self, cls_score: Tensor, rois: Tensor,
                    sampling_results: List[SamplingResult],
                    rcnn_train_cfg: ConfigDict, **kwargs) -> dict:
        """Calculate the loss based on the features extracted by the bbox head."""
        cls_targets = self.get_targets(sampling_results, rcnn_train_cfg)
        labels, _ = cls_targets

        losses = dict()
        # Only use the cls_score
        if cls_score is not None:
            if self.background_class:
                labels = labels[:, 1:]  # Get valid labels (ignore first one)
                cls_score = cls_score[:, 1:]
            pos_inds = torch.sum(labels, dim=-1) > 0
            cls_score = cls_score[pos_inds]
            labels = labels[pos_inds]
            pred_boxes = rois[pos_inds, 1:5]  # Assuming rois shape is (N, 5)

            # Compute First Recall/Precisions
            #   This has to be done first before normalising the label-space.
            recall_thr, prec_thr, recall_k, prec_k = self.topk_accuracy(
                cls_score, labels, thr=0.5)
            losses['recall@thr=0.5'] = recall_thr
            losses['prec@thr=0.5'] = prec_thr
            for i, k in enumerate(self.topk):
                losses[f'recall@top{k}'] = recall_k[i]
                losses[f'prec@top{k}'] = prec_k[i]

            # 获取 target_boxes，这里假设 sampling_results 包含 target_boxes
            # 具体实现取决于您的数据结构和任务设置
            target_boxes = []
            for res in sampling_results:
                if res.pos_gt_bboxes is not None and len(res.pos_gt_bboxes) > 0:
                    target_boxes.append(res.pos_gt_bboxes)
            if len(target_boxes) > 0:
                # 使用 torch.cat 而不是 torch.stack
                target_boxes = torch.cat(target_boxes, dim=0).to(pred_boxes.device)
            else:
                # 如果没有正样本，则返回空损失
                return dict(loss_bbox=losses, bbox_targets=cls_targets)

            # 确保 pred_boxes 和 target_boxes 的形状匹配
            # 这里只是一个简单的示例，实际情况可能需要根据您的数据进行调整
            if pred_boxes.shape != target_boxes.shape:
                # 这里假设每个预测框对应一个目标框
                # 您需要根据具体情况调整匹配策略
                min_len = min(pred_boxes.shape[0], target_boxes.shape[0])
                pred_boxes = pred_boxes[:min_len]
                target_boxes = target_boxes[:min_len]

            # 计算加权 GIoU 损失
            loss_bbox = self.weighted_giou_loss(cls_score, labels, pred_boxes, target_boxes)
            losses['loss_bbox'] = loss_bbox

        return dict(loss_bbox=losses, bbox_targets=cls_targets)


    def predict_by_feat(self,
                        rois: Tuple[Tensor],
                        cls_scores: Tuple[Tensor],
                        batch_img_metas: List[dict],
                        rcnn_test_cfg: Optional[ConfigDict] = None,
                        **kwargs) -> InstanceList:
        """Transform a batch of output features extracted from the head into
        bbox results.

        Args:
            rois (tuple[Tensor]): Tuple of boxes to be transformed.
                Each has shape  (num_boxes, 5). last dimension 5 arrange as
                (batch_index, x1, y1, x2, y2).
            cls_scores (tuple[Tensor]): Tuple of box scores, each has shape
                (num_boxes, num_classes + 1).
            batch_img_metas (list[dict]): List of image information.
            rcnn_test_cfg (obj:`ConfigDict`, optional): `test_cfg` of RCNN.
                Defaults to None.
            rescale (bool): If True, return boxes in original image space.
                Defaults to False.

        Returns:
            list[:obj:`InstanceData`]: Instance segmentation
            results of each image after the post process.
            Each item usually contains following keys.

                - scores (Tensor): Classification scores, has a shape
                  (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                  (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                  the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        result_list = []
        for img_id in range(len(batch_img_metas)):
            img_meta = batch_img_metas[img_id]
            results = self._predict_by_feat_single(
                roi=rois[img_id],
                cls_score=cls_scores[img_id],
                img_meta=img_meta,
                rcnn_test_cfg=rcnn_test_cfg,
                **kwargs)
            result_list.append(results)

        return result_list

    def _predict_by_feat_single(self,
                                roi: Tensor,
                                cls_score: Tensor,
                                img_meta: dict,
                                rcnn_test_cfg: Optional[ConfigDict] = None,
                                **kwargs) -> InstanceData:
        """Transform a single image's features extracted from the head into
        bbox results.

        Args:
            roi (Tensor): Boxes to be transformed. Has shape (num_boxes, 5).
                last dimension 5 arrange as (batch_index, x1, y1, x2, y2).
            cls_score (Tensor): Box scores, has shape (num_boxes, num_classes + 1).
            bbox_pred (Tensor): Box energies / deltas.
                has shape (num_boxes, num_classes * 4).
            img_meta (dict): image information.
            rescale (bool): If True, return boxes in original image space.
                Defaults to False.
            rcnn_test_cfg (obj:`ConfigDict`): `test_cfg` of Bbox Head.
                Defaults to None

        Returns:
            :obj:`InstanceData`: Detection results of each image\
            Each item usually contains following keys.

                - scores (Tensor): Classification scores, has a shape
                  (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                  (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                  the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        results = InstanceData()

        # might be used by testing w. augmentation
        if isinstance(cls_score, list):
            cls_score = sum(cls_score) / float(len(cls_score))

        # Handle Multi/Single Label
        if cls_score is not None:
            if self.multilabel:
                scores = cls_score.sigmoid()
            else:
                scores = cls_score.softmax(dim=1)
        else:
            scores = None

        bboxes = roi[:, 1:]
        assert bboxes.shape[-1] == 4

        # First reverse the flip
        img_h, img_w = img_meta['img_shape']
        if img_meta.get('flip', False):
            bboxes_ = bboxes.clone()
            bboxes_[:, 0] = img_w - 1 - bboxes[:, 2]
            bboxes_[:, 2] = img_w - 1 - bboxes[:, 0]
            bboxes = bboxes_

        # Then normalize the bbox to [0, 1]
        bboxes[:, 0::2] /= img_w
        bboxes[:, 1::2] /= img_h

        def _bbox_crop_undo(bboxes, crop_quadruple):
            decropped = bboxes.clone()

            if crop_quadruple is not None:
                x1, y1, tw, th = crop_quadruple
                decropped[:, 0::2] = bboxes[..., 0::2] * tw + x1
                decropped[:, 1::2] = bboxes[..., 1::2] * th + y1

            return decropped

        crop_quadruple = img_meta.get('crop_quadruple', np.array([0, 0, 1, 1]))
        bboxes = _bbox_crop_undo(bboxes, crop_quadruple)

        results.bboxes = bboxes
        results.scores = scores

        return results
