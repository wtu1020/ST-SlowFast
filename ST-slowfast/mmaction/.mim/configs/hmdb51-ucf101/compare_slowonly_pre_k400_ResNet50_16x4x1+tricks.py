_base_ = '/data/yxz/mmaction2/configs/_base_/default_runtime.py'

# ==========================================================
# ✅ 模型定义（SlowOnly + Tricks）
# ==========================================================
model = dict(
    type='Recognizer3D',
    backbone=dict(
        type='ResNet3dSlowOnly',
        depth=50,
        pretrained2d=False,
        lateral=False,
        num_stages=4,
        conv1_kernel=(1, 7, 7),
        conv1_stride_t=1,
        pool1_stride_t=1,
        spatial_strides=(1, 2, 2, 1),
        norm_cfg=dict(type='BN3d', requires_grad=True)
    ),
    cls_head=dict(
        type='I3DHead',
        in_channels=2048,
        num_classes=101,   # ✅ UCF101 共 101 类
        spatial_type='avg',
        dropout_ratio=0.5,
        average_clips='prob'
    ),
    data_preprocessor=dict(
        type='ActionDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        format_shape='NCTHW'
    )
)

# ==========================================================
# ✅ 数据集路径定义（UCF101）
# ==========================================================
dataset_type = 'VideoDataset'
data_root = '/data/yxz/mmaction2/data/ucf101/videos/UCF-101'
data_root_val = '/data/yxz/mmaction2/data/ucf101/videos/UCF-101'
ann_file_train = '/data/yxz/mmaction2/data/ucf101/ucf101_train_split_1_videos.txt'
ann_file_val = '/data/yxz/mmaction2/data/ucf101/ucf101_val_split_1_videos.txt'
# 可选：若你有独立 test 列表，解开下面并把 test_dataloader 指向它
# ann_file_test  = '/data/person/yxz/mmaction2/data/ucf101/ucf101_test_split_1_videos.txt'

# ==========================================================
# ✅ 数据预处理 pipeline（SlowOnly + Tricks）
# ==========================================================
file_client_args = dict(io_backend='disk')

train_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(type='SampleFrames', clip_len=16, frame_interval=4, num_clips=1),
    dict(type='DecordDecode'),
    dict(type='RandomRescale', scale_range=(256, 320)),  # ✅ 随机缩放
    dict(type='RandomCrop', size=224),                   # ✅ 随机裁剪
    dict(type='Flip', flip_ratio=0.5),                   # ✅ 随机水平翻转
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs'),
]

val_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(type='SampleFrames', clip_len=16, frame_interval=4, num_clips=1, test_mode=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='CenterCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs'),
]
test_pipeline = val_pipeline

# ==========================================================
# ✅ dataloader 定义
# ==========================================================
train_dataloader = dict(
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_train,
        data_prefix=dict(video=data_root),
        pipeline=train_pipeline,
    ),
)
val_dataloader = dict(
    batch_size=1,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=ann_file_val,
        data_prefix=dict(video=data_root_val),
        pipeline=val_pipeline,
        test_mode=True,
    ),
)
test_dataloader = val_dataloader
# 如需单独测试集，请改为：
# test_dataloader = dict(
#     batch_size=1, num_workers=8, persistent_workers=True,
#     sampler=dict(type='DefaultSampler', shuffle=False),
#     dataset=dict(
#         type=dataset_type,
#         ann_file=ann_file_test,
#         data_prefix=dict(video=data_root_val),
#         pipeline=test_pipeline,
#         test_mode=True)
# )

# ==========================================================
# ✅ 评价指标（UCF101 常用）
# ==========================================================
val_evaluator = dict(
    type='AccMetric',
    metric_list=('top_k_accuracy', 'mean_class_accuracy'),
)
test_evaluator = val_evaluator

# ==========================================================
# ✅ 训练与验证流程
# ==========================================================
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=100, val_begin=1, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ==========================================================
# ✅ 优化器 & 学习率调度（含 CosineAnnealing + warmup）
# ==========================================================
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=True,
        begin=0,
        end=5,
        convert_to_iter_based=True,
    ),
    dict(
        type='CosineAnnealingLR',
        T_max=95,
        eta_min=0,
        by_epoch=True,
        begin=5,
        end=100,
        convert_to_iter_based=True,
    ),
]

optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=1e-4),
    clip_grad=dict(max_norm=40, norm_type=2),
)

default_hooks = dict(checkpoint=dict(max_keep_ckpts=2))

# ==========================================================
# ✅ 自动学习率缩放
# ==========================================================
auto_scale_lr = dict(enable=False, base_batch_size=128)

# ==========================================================
# ✅ 预训练权重（可选：Kinetics400）
# ==========================================================
load_from = None
# 如需加载 SlowOnly 的 K400 预训练，改为：
# load_from = ('https://download.openmmlab.com/mmaction/recognition/slowonly/'
#   'slowonly_nl_embedded_gaussian_r50_4x16x1_150e_kinetics400_rgb/'
#   'slowonly_nl_embedded_gaussian_r50_4x16x1_150e_kinetics400_rgb_20210308-0d6e5a69.pth')
