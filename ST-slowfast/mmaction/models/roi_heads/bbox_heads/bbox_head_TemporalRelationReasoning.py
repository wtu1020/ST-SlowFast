from typing import List, Optional, Tuple, Union, Dict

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


# 兼容性处理：跨熵损失函数
if pv.parse(torch.__version__) < pv.parse('1.10'):

    def cross_entropy_loss(input, target, reduction='none'):
        input = input.log_softmax(dim=-1)  # 计算 Softmax 的对数
        loss = -(input * target).sum(dim=-1)  # 手动计算损失
        if reduction.lower() == 'mean':
            return loss.mean()
        elif reduction.lower() == 'sum':
            return loss.sum()
        else:
            return loss
else:
    cross_entropy_loss = F.cross_entropy


class TemporalRelationModule(nn.Module):
    """
    时序关系推理模块，捕捉视频中不同时间步之间的关系。

    Args:
        in_channels (int): 输入特征的通道数。
        relation_channels (int): 时序关系模块中隐藏层的通道数。
        num_relations (int): 关系的层级数。
    """

    def __init__(self, in_channels: int, relation_channels: int, num_relations: int = 3):
        super(TemporalRelationModule, self).__init__()
        self.num_relations = num_relations
        self.relation_layers = nn.ModuleList()
        for _ in range(num_relations):
            self.relation_layers.append(
                nn.Sequential(
                    nn.Linear(in_channels * 2, relation_channels),
                    nn.ReLU(),
                    nn.Linear(relation_channels, in_channels)
                )
            )
        self.fc = nn.Linear(in_channels * num_relations, in_channels)

    def forward(self, x: Tensor) -> Tensor:
        """
        前向传播。

        Args:
            x (Tensor): 输入特征，形状为 (batch_size, time_steps, in_channels)

        Returns:
            Tensor: 输出特征，形状为 (batch_size, in_channels)
        """
        batch_size, time_steps, in_channels = x.size()
        relations = []
        for relation_layer in self.relation_layers:
            # 随机选择两个时间步进行关系建模
            t1, t2 = torch.randint(0, time_steps, (2,), device=x.device)
            x1 = x[:, t1, :]  # (batch_size, in_channels)
            x2 = x[:, t2, :]  # (batch_size, in_channels)
            relation = torch.cat([x1, x2], dim=1)  # (batch_size, in_channels * 2)
            relation = relation_layer(relation)  # (batch_size, in_channels)
            relations.append(relation)
        # 将所有关系特征拼接起来
        relations = torch.cat(relations, dim=1)  # (batch_size, in_channels * num_relations)
        # 通过全连接层整合关系特征
        out = self.fc(relations)  # (batch_size, in_channels)
        return out


class BBoxHeadAVA(nn.Module):
    """
    简单的 RoI 头部，仅包含一个全连接层用于分类，并集成时序关系推理模块。

    Args:
        background_class (bool): 是否将类 0 设为背景类，并在计算损失时忽略它。
        temporal_pool_type (str): 时序池化类型，选择 'avg' 或 'max'。默认为 'avg'。
        spatial_pool_type (str): 空间池化类型，选择 'avg' 或 'max'。默认为 'max'。
        in_channels (int): 输入特征的通道数。默认为 2048。
        focal_alpha (float): Focal Loss 的超参数 alpha。默认为 1。
        focal_gamma (float): Focal Loss 的超参数 gamma。默认为 0。
        num_classes (int): 类别数量。默认为 81。
        dropout_ratio (float): Dropout 比例，范围 [0, 1]。默认为 0。
        dropout_before_pool (bool): 是否在空间时序池化前应用 Dropout。默认为 True。
        topk (int 或 Tuple[int]): 用于评估 Top-K 准确率的参数。默认为 (1, 5)。
        multilabel (bool): 是否用于多标签任务。默认为 True。
        mlp_head (bool): 是否使用 MLP 作为分类头。默认为 False，即使用单一线性头。
        use_temporal_relation (bool): 是否启用时序关系推理模块。默认为 False。
        temporal_relation_params (Optional[dict]): 时序关系模块的初始化参数。
    """

    def __init__(
            self,
            background_class: bool,
            temporal_pool_type: str = 'avg',
            spatial_pool_type: str = 'max',
            in_channels: int = 2048,
            focal_gamma: float = 0.,
            focal_alpha: float = 1.,
            num_classes: int = 81,
            dropout_ratio: float = 0,
            dropout_before_pool: bool = True,
            topk: Union[int, Tuple[int]] = (1, 5),
            multilabel: bool = True,
            mlp_head: bool = False,
            use_temporal_relation: bool = False,
            temporal_relation_params: Optional[Dict] = None,
            **kwargs) -> None:
        super(BBoxHeadAVA, self).__init__()
        assert temporal_pool_type in ['max', 'avg'], "Invalid temporal_pool_type"
        assert spatial_pool_type in ['max', 'avg'], "Invalid spatial_pool_type"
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

        # 处理 topk 参数
        if topk is None:
            self.topk = ()
        elif isinstance(topk, int):
            self.topk = (topk, )
        elif isinstance(topk, tuple):
            assert all([isinstance(k, int) for k in topk]), "topk 元素必须为整数"
            self.topk = topk
        else:
            raise TypeError('topk 应该是 int 或 tuple[int]，但获得了 {}'.format(type(topk)))
        # 在计算准确率时忽略类 0，因此 topk 不能等于 num_classes
        assert all([k < num_classes for k in self.topk]), "topk 不能大于或等于 num_classes"

        # 时序池化
        if self.temporal_pool_type == 'avg':
            self.temporal_pool = nn.AdaptiveAvgPool3d((1, None, None))
        else:
            self.temporal_pool = nn.AdaptiveMaxPool3d((1, None, None))
        
        # 空间池化
        if self.spatial_pool_type == 'avg':
            self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))
        else:
            self.spatial_pool = nn.AdaptiveMaxPool3d((None, 1, 1))

        # Dropout 层
        if dropout_ratio > 0:
            self.dropout = nn.Dropout(dropout_ratio)

        # 分类头
        if mlp_head:
            self.fc_cls = nn.Sequential(
                nn.Linear(in_channels, in_channels),
                nn.ReLU(),
                nn.Linear(in_channels, num_classes)
            )
        else:
            self.fc_cls = nn.Linear(in_channels, num_classes)

        # 初始化时序关系模块
        self.use_temporal_relation = use_temporal_relation
        if self.use_temporal_relation:
            if temporal_relation_params is None:
                temporal_relation_params = {
                    'in_channels': in_channels,
                    'relation_channels': 512,
                    'num_relations': 3
                }
            self.temporal_relation = TemporalRelationModule(**temporal_relation_params)

        # 初始化权重
        self.init_weights()

    def init_weights(self) -> None:
        """初始化分类头的权重。"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: Tensor) -> Tensor:
        """
        前向传播，计算分类得分。

        Args:
            x (Tensor): 输入特征，形状为 (batch_size, channels, depth, height, width)

        Returns:
            Tensor: 分类得分，形状为 (batch_size, num_classes)
        """
        if self.dropout_before_pool and self.dropout_ratio > 0:
            x = self.dropout(x)

        # 时序池化
        x = self.temporal_pool(x)
        # 空间池化
        x = self.spatial_pool(x)

        # 调整特征形状为 (batch_size, channels, time_steps)
        batch, channels, depth, height, width = x.size()
        x = x.view(batch, channels, -1)  # (batch_size, channels, time_steps)

        if self.use_temporal_relation:
            # 调整形状以适应 TemporalRelationModule
            x = x.permute(0, 2, 1)  # (batch_size, time_steps, channels)
            x = self.temporal_relation(x)  # (batch_size, channels)
        else:
            # 如果不使用时序关系模块，进行平均池化
            x = x.mean(dim=2)  # (batch_size, channels)

        if not self.dropout_before_pool and self.dropout_ratio > 0:
            x = self.dropout(x)

        # 分类头
        cls_score = self.fc_cls(x)  # (batch_size, num_classes)
        return cls_score

    @staticmethod
    def get_targets(sampling_results: List[SamplingResult],
                   rcnn_train_cfg: ConfigDict) -> tuple:
        """
        获取训练目标。

        Args:
            sampling_results (List[SamplingResult]): 所有图像在采样后的分配结果。
            rcnn_train_cfg (ConfigDict): RCNN 的训练配置。

        Returns:
            tuple: 分类目标。
        """
        pos_proposals = [res.pos_priors for res in sampling_results]
        neg_proposals = [res.neg_priors for res in sampling_results]
        pos_gt_labels = [res.pos_gt_labels for res in sampling_results]
        cls_targets = bbox_target(pos_proposals, neg_proposals, pos_gt_labels,
                                  rcnn_train_cfg)
        return cls_targets

    @staticmethod
    def get_recall_prec(pred_vec: Tensor, target_vec: Tensor) -> tuple:
        """
        计算召回率和精确率。

        Args:
            pred_vec (Tensor): 预测向量，形状为 (N, C)，元素为 0 或 1。
            target_vec (Tensor): 目标向量，形状为 (N, C)，元素为 0 或 1。

        Returns:
            tuple: 召回率和精确率的均值。
        """
        correct = pred_vec & target_vec
        recall = correct.sum(1) / target_vec.sum(1).float()  # 强制转换为 Float
        prec = correct.sum(1) / (pred_vec.sum(1) + 1e-6)
        return recall.mean(), prec.mean()

    @staticmethod
    def topk_to_matrix(probs: Tensor, k: int) -> Tensor:
        """
        将 top-k 转换为二进制矩阵。

        Args:
            probs (Tensor): 概率向量，形状为 (N, C)。
            k (int): Top-K 的 K 值。

        Returns:
            Tensor: 二进制矩阵，形状为 (N, C)。
        """
        topk_labels = probs.topk(k, 1, True, True)[1]
        topk_matrix = probs.new_full(probs.size(), 0, dtype=torch.bool)
        for i in range(probs.shape[0]):
            topk_matrix[i, topk_labels[i]] = 1
        return topk_matrix

    def topk_accuracy(self,
                      pred: Tensor,
                      target: Tensor,
                      thr: float = 0.5) -> tuple:
        """
        计算 Top-K 准确率。

        Args:
            pred (Tensor): 预测得分，形状为 (N, C)。
            target (Tensor): 目标向量，形状为 (N, C)。
            thr (float): 阈值，仅在多标签场景中使用。

        Returns:
            tuple: (召回率@thr, 精确率@thr, 召回率@topk, 精确率@topk)
        """
        # 定义目标向量
        target_bool = target > 0.5

        # 根据多标签或单标签分支处理预测
        if self.multilabel:
            pred = pred.sigmoid()
        else:
            pred = pred.softmax(dim=1)

        # 在阈值处计算
        if self.multilabel:
            pred_bool = pred > thr
        else:
            pred_bool = self.topk_to_matrix(pred, 1)
        recall_thr, prec_thr = self.get_recall_prec(pred_bool, target_bool)

        # 在不同的 Top-K 上计算
        recalls_k, precs_k = [], []
        for k in self.topk:
            pred_bool = self.topk_to_matrix(pred, k)
            recall, prec = self.get_recall_prec(pred_bool, target_bool)
            recalls_k.append(recall)
            precs_k.append(prec)

        return recall_thr, prec_thr, recalls_k, precs_k

    def loss_and_target(self, cls_score: Tensor, rois: Tensor,
                        sampling_results: List[SamplingResult],
                        rcnn_train_cfg: ConfigDict, **kwargs) -> dict:
        """
        计算损失。

        Args:
            cls_score (Tensor): 分类预测结果，形状为 (batch_size * num_proposals, num_classes)。
            rois (Tensor): RoIs，形状为 (batch_size * num_proposals, 5)。
            sampling_results (List[SamplingResult]): 采样结果列表。
            rcnn_train_cfg (ConfigDict): RCNN 的训练配置。
            **kwargs: 其他参数。

        Returns:
            dict: 包含损失组件的字典。
        """
        cls_targets = self.get_targets(sampling_results, rcnn_train_cfg)
        labels, _ = cls_targets

        losses = dict()
        # 仅使用 cls_score
        if cls_score is not None:
            if self.background_class:
                labels = labels[:, 1:]  # 获取有效标签（忽略第一个类）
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

            # 如果是单标签，确保目标标签之和为 1
            if not self.multilabel and self.background_class:
                labels = labels / labels.sum(dim=1, keepdim=True)

            # 选择损失函数
            if self.multilabel:
                loss_func = F.binary_cross_entropy_with_logits
            else:
                loss_func = cross_entropy_loss

            # 计算损失
            loss = loss_func(cls_score, labels, reduction='none')
            pt = torch.exp(-loss)
            F_loss = self.focal_alpha * (1 - pt)**self.focal_gamma * loss
            losses['loss_action_cls'] = torch.mean(F_loss)

        return dict(loss_bbox=losses, bbox_targets=cls_targets)

    def predict_by_feat(self,
                        rois: Tuple[Tensor],
                        cls_scores: Tuple[Tensor],
                        batch_img_metas: List[dict],
                        rcnn_test_cfg: Optional[ConfigDict] = None,
                        **kwargs) -> InstanceList:
        """
        将头部输出特征转换为边界框结果。

        Args:
            rois (tuple[Tensor]): 边界框元组，每个元素形状为 (num_boxes, 5)。
            cls_scores (tuple[Tensor]): 分类得分元组，每个元素形状为 (num_boxes, num_classes)。
            batch_img_metas (List[dict]): 每个图像的信息。
            rcnn_test_cfg (Optional[ConfigDict]): 测试配置。
            **kwargs: 其他参数。

        Returns:
            list[InstanceData]: 每个图像的实例分割结果。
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
        """
        将单张图像的特征转换为边界框结果。

        Args:
            roi (Tensor): 边界框，形状为 (num_boxes, 5)。
            cls_score (Tensor): 分类得分，形状为 (num_boxes, num_classes)。
            img_meta (dict): 图像信息。
            rcnn_test_cfg (Optional[ConfigDict]): 测试配置。
            **kwargs: 其他参数。

        Returns:
            InstanceData: 边界框检测结果。
        """
        results = InstanceData()

        # 可能用于测试时的增强
        if isinstance(cls_score, list):
            cls_score = sum(cls_score) / float(len(cls_score))

        # 处理多标签或单标签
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

        # 然后将边界框归一化到 [0, 1]
        bboxes[:, 0::2] /= img_w
        bboxes[:, 1::2] /= img_h

        def _bbox_crop_undo(bboxes, crop_quadruple):
            """
            取消裁剪操作。

            Args:
                bboxes (Tensor): 边界框，形状为 (N, 4)。
                crop_quadruple (Tensor or array): 裁剪四元组 (x1, y1, tw, th)。

            Returns:
                Tensor: 取消裁剪后的边界框。
            """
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