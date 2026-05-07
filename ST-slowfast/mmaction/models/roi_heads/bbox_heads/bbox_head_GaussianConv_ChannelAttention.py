from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.task_modules.samplers import SamplingResult
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData
from packaging import version as pv
from torch import Tensor

from mmaction.structures.bbox import bbox_target
from mmaction.utils import InstanceList

if pv.parse(torch.__version__) < pv.parse('1.10'):

    def cross_entropy_loss(input, target, reduction='None'):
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


class ChannelAttention(nn.Module):
    """简单的通道注意力模块，通过全局平均池化生成通道权重。"""

    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool3d(1)  # (B, C, 1, 1, 1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch, channels, _, _, _ = x.size()
        y = self.global_avg_pool(x).view(batch, channels)  # (B, C)
        y = self.fc(y).view(batch, channels, 1, 1, 1)  # (B, C, 1, 1, 1)
        return x * y.expand_as(x)  # (B, C, T, H, W)


class GaussianConv3d(nn.Module):
    """3D 卷积层，卷积核初始化为高斯核。"""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, sigma=1.0):
        super(GaussianConv3d, self).__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, 
                              padding=padding, bias=False)
        self._initialize_weights(sigma)
    
    def _initialize_weights(self, sigma):
        # 创建高斯核
        kernel = self._gaussian_kernel3d(self.conv.kernel_size, sigma)
        # 归一化核
        kernel = kernel / kernel.sum()
        # 调整维度为 (out_channels, in_channels, D, H, W)
        kernel = kernel.view(1, 1, *self.conv.kernel_size)
        kernel = kernel.repeat(self.conv.out_channels, self.conv.in_channels, 1, 1, 1)
        # 赋值给卷积层权重
        with torch.no_grad():
            self.conv.weight.copy_(kernel)
    
    def _gaussian_kernel3d(self, kernel_size, sigma):
        """生成 3D 高斯核。"""
        grids = [torch.arange(-(k//2), k//2 + 1) for k in kernel_size]
        grid = torch.meshgrid(*grids, indexing='ij')  # (D, H, W)
        grid = torch.stack(grid, dim=-1).float()  # (D, H, W, 3)
        mean = torch.tensor([(k//2) for k in kernel_size], dtype=torch.float32)
        var = torch.tensor([sigma**2 for _ in kernel_size], dtype=torch.float32)
        exponent = -((grid - mean) ** 2 / (2 * var)).sum(dim=-1)
        kernel = torch.exp(exponent)
        return kernel
    
    def forward(self, x):
        return self.conv(x)


class BBoxHeadAVA(nn.Module):
    """最简单的 RoI 头，添加了高斯卷积和通道注意力模块以增强分类性能。

    Args:
        background_class (bool): 是否将类别 0 设为背景类，并在计算损失时忽略。
        temporal_pool_type (str): 时间池化类型，选择 "avg" 或 "max"，默认为 "avg"。
        spatial_pool_type (str): 空间池化类型，选择 "avg" 或 "max"，默认为 "max"。
        in_channels (int): 输入通道数，默认为 2048。
        focal_gamma (float): Focal Loss 的 gamma 参数，默认为 0。
        focal_alpha (float): Focal Loss 的 alpha 参数，默认为 1。
        num_classes (int): 类别数，默认为 81。
        dropout_ratio (float): dropout 比例，范围 [0, 1]，默认为 0。
        dropout_before_pool (bool): 是否在池化前应用 dropout，默认为 True。
        topk (int 或 Tuple[int]): 评估 Top-K 准确率的参数，默认为 (1, 5)。
        multilabel (bool): 是否用于多标签任务，默认为 True。
        mlp_head (bool): 是否使用 MLP 作为分类头，默认为 False，即使用单一线性层。
        use_gaussian_conv (bool): 是否使用高斯卷积，默认为 True。
        gaussian_sigma (float): 高斯核的 sigma 值，默认为 1.0。
        use_attention (bool): 是否使用通道注意力模块，默认为 True。
        attention_reduction (int): 通道注意力模块的缩减比例，默认为 16。
    """

    def __init__(
            self,
            background_class: bool,
            temporal_pool_type: str = 'avg',
            spatial_pool_type: str = 'max',
            in_channels: int = 2048,
            focal_gamma: float = 0.,
            focal_alpha: float = 1.,
            num_classes: int = 81,  # 第一个类保留（BBox 作为正/负样本）
            dropout_ratio: float = 0,
            dropout_before_pool: bool = True,
            topk: Union[int, Tuple[int]] = (1, 5),
            multilabel: bool = True,
            mlp_head: bool = False,
            use_gaussian_conv: bool = True,
            gaussian_sigma: float = 1.0,
            use_attention: bool = True,
            attention_reduction: int = 16) -> None:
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

        if topk is None:
            self.topk = ()
        elif isinstance(topk, int):
            self.topk = (topk, )
        elif isinstance(topk, tuple):
            assert all([isinstance(k, int) for k in topk])
            self.topk = topk
        else:
            raise TypeError('topk 应为 int 或 tuple[int]，但获得了 {type(topk)}')
        # 计算准确率时忽略类别 0，因此 topk 不能等于类别数
        assert all([k < num_classes for k in self.topk])

        # 高斯卷积
        if use_gaussian_conv:
            self.gaussian_conv = GaussianConv3d(in_channels, in_channels, kernel_size=3, padding=1, sigma=gaussian_sigma)
        else:
            self.gaussian_conv = None

        # 通道注意力模块
        if use_attention:
            self.attention = ChannelAttention(in_channels, reduction=attention_reduction)
        else:
            self.attention = None

        # 池化
        if self.temporal_pool_type == 'avg':
            self.temporal_pool = nn.AdaptiveAvgPool3d((1, None, None))
        else:
            self.temporal_pool = nn.AdaptiveMaxPool3d((1, None, None))
        if self.spatial_pool_type == 'avg':
            self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))
        else:
            self.spatial_pool = nn.AdaptiveMaxPool3d((None, 1, 1))

        if dropout_ratio > 0:
            self.dropout = nn.Dropout(dropout_ratio)

        if mlp_head:
            self.fc_cls = nn.Sequential(
                nn.Linear(in_channels, in_channels), nn.ReLU(),
                nn.Linear(in_channels, num_classes))
        else:
            self.fc_cls = nn.Linear(in_channels, num_classes)

    def init_weights(self) -> None:
        """初始化分类头的权重。"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, GaussianConv3d):
                # GaussianConv3d 已经初始化其权重
                pass
            elif isinstance(m, ChannelAttention):
                nn.init.xavier_normal_(m.fc[0].weight)
                nn.init.constant_(m.fc[0].bias, 0)
                nn.init.xavier_normal_(m.fc[2].weight)
                nn.init.constant_(m.fc[2].bias, 0)

    def forward(self, x: Tensor) -> Tensor:
        """根据 ROI 特征计算分类 logits。"""
        if self.dropout_before_pool and self.dropout_ratio > 0:
            x = self.dropout(x)

        # 应用高斯卷积（如果启用）
        if self.gaussian_conv is not None:
            x = self.gaussian_conv(x)

        # 应用通道注意力模块（如果启用）
        if self.attention is not None:
            x = self.attention(x)

        # 池化
        x = self.temporal_pool(x)
        x = self.spatial_pool(x)

        if not self.dropout_before_pool and self.dropout_ratio > 0:
            x = self.dropout(x)

        x = x.view(x.size(0), -1)
        cls_score = self.fc_cls(x)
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
        """计算多标签和单标签场景下的召回率和精确率。

        Args:
            pred_vec (Tensor[N x C]): 每个元素为 0 或 1
            target_vec (Tensor[N x C]): 每个元素为 0 或 1 - 对于单标签，预计只有一个元素为 1
        """
        correct = pred_vec & target_vec
        recall = correct.sum(dim=1) / target_vec.sum(dim=1).float()  # 强制转换为 Float
        prec = correct.sum(dim=1) / (pred_vec.sum(dim=1) + 1e-6)
        return recall.mean(), prec.mean()

    @staticmethod
    def topk_to_matrix(probs: Tensor, k: int) -> Tensor:
        """将 top-k 转换为二进制矩阵。"""
        topk_labels = probs.topk(k, dim=1, largest=True, sorted=True)[1]
        topk_matrix = probs.new_zeros(probs.size(), dtype=torch.bool)
        for i in range(probs.size(0)):
            topk_matrix[i, topk_labels[i]] = 1
        return topk_matrix

    def topk_accuracy(self,
                     pred: Tensor,
                     target: Tensor,
                     thr: float = 0.5) -> tuple:
        """计算多标签和单标签场景下的 Top-K 准确率。

        Args:
            pred (Tensor): 预测分数
            target (Tensor): 真实标签
            thr (float): 阈值，默认为 0.5
        """
        # 定义目标向量
        target_bool = target > 0.5

        # 根据是否为多标签任务处理预测
        if self.multilabel:
            pred = pred.sigmoid()
        else:
            pred = pred.softmax(dim=1)

        # 在阈值下计算（对于单标签任务，k=1）
        if self.multilabel:
            pred_bool = pred > thr
        else:
            pred_bool = self.topk_to_matrix(pred, 1)
        recall_thr, prec_thr = self.get_recall_prec(pred_bool, target_bool)

        # 在不同的 k 下计算
        recalls_k, precs_k = [], []
        for k in self.topk:
            pred_bool = self.topk_to_matrix(pred, k)
            recall, prec = self.get_recall_prec(pred_bool, target_bool)
            recalls_k.append(recall)
            precs_k.append(prec)

        # 返回所有结果
        return recall_thr, prec_thr, recalls_k, precs_k

    def loss_and_target(self, cls_score: Tensor, rois: Tensor,
                       sampling_results: List[SamplingResult],
                       rcnn_train_cfg: ConfigDict, **kwargs) -> dict:
        """基于 bbox 头提取的特征计算损失。

        Args:
            cls_score (Tensor): 分类预测结果，形状为 (batch_size * num_proposals, num_classes)
            rois (Tensor): RoIs，形状为 (batch_size * num_proposals, 5)
            sampling_results (List[SamplingResult]): 采样结果
            rcnn_train_cfg (ConfigDict): 训练配置

        Returns:
            dict: 损失组件的字典
        """
        cls_targets = self.get_targets(sampling_results, rcnn_train_cfg)
        labels, _ = cls_targets

        losses = dict()
        # 仅使用 cls_score
        if cls_score is not None:
            if self.background_class:
                labels = labels[:, 1:]  # 获取有效标签（忽略第一个）
                cls_score = cls_score[:, 1:]
            pos_inds = torch.sum(labels, dim=-1) > 0
            cls_score = cls_score[pos_inds]
            labels = labels[pos_inds]

            # 计算召回率和精确率
            recall_thr, prec_thr, recall_k, prec_k = self.topk_accuracy(
                cls_score, labels, thr=0.5)
            losses['recall@thr=0.5'] = recall_thr
            losses['prec@thr=0.5'] = prec_thr
            for i, k in enumerate(self.topk):
                losses[f'recall@top{k}'] = recall_k[i]
                losses[f'prec@top{k}'] = prec_k[i]

            # 如果是单标签任务，确保目标标签之和为 1
            if not self.multilabel and self.background_class:
                labels = labels / labels.sum(dim=1, keepdim=True)

            # 根据单/多标签任务选择损失函数
            if self.multilabel:
                loss_func = F.binary_cross_entropy_with_logits
            else:
                loss_func = cross_entropy_loss

            # 计算损失
            loss = loss_func(cls_score, labels, reduction='none')
            pt = torch.exp(-loss)
            F_loss = self.focal_alpha * (1 - pt) ** self.focal_gamma * loss
            losses['loss_action_cls'] = torch.mean(F_loss)

        return dict(loss_bbox=losses, bbox_targets=cls_targets)

    def predict_by_feat(self,
                        rois: Tuple[Tensor],
                        cls_scores: Tuple[Tensor],
                        batch_img_metas: List[dict],
                        rcnn_test_cfg: Optional[ConfigDict] = None,
                        **kwargs) -> InstanceList:
        """将来自头部的输出特征转换为 bbox 结果。

        Args:
            rois (tuple[Tensor]): 需要转换的框，形状为 (num_boxes, 5)
            cls_scores (tuple[Tensor]): 框分数，形状为 (num_boxes, num_classes)
            batch_img_metas (List[dict]): 图像信息列表
            rcnn_test_cfg (Optional[ConfigDict]): 测试配置
            **kwargs: 其他参数

        Returns:
            list[InstanceData]: 每张图像的检测结果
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
        """将单张图像的特征转换为 bbox 结果。

        Args:
            roi (Tensor): 需要转换的框，形状为 (num_boxes, 5)
            cls_score (Tensor): 框分数，形状为 (num_boxes, num_classes)
            img_meta (dict): 图像信息
            rcnn_test_cfg (Optional[ConfigDict]): 测试配置
            **kwargs: 其他参数

        Returns:
            InstanceData: 检测结果
        """
        results = InstanceData()

        # 处理测试时的增强
        if isinstance(cls_score, list):
            cls_score = sum(cls_score) / float(len(cls_score))

        # 处理多标签和单标签
        if cls_score is not None:
            if self.multilabel:
                scores = cls_score.sigmoid()
            else:
                scores = cls_score.softmax(dim=-1)
        else:
            scores = None

        bboxes = roi[:, 1:]
        assert bboxes.shape[-1] == 4

        # 先反转翻转操作
        img_h, img_w = img_meta['img_shape']
        if img_meta.get('flip', False):
            bboxes_ = bboxes.clone()
            bboxes_[:, 0] = img_w - 1 - bboxes[:, 2]
            bboxes_[:, 2] = img_w - 1 - bboxes[:, 0]
            bboxes = bboxes_

        # 然后将 bbox 归一化到 [0, 1]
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
