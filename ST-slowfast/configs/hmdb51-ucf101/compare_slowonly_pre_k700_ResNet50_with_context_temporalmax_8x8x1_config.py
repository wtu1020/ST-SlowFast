# ==========================================================
# ✅ 基础配置
# ==========================================================
_base_ = '/data/yxz/mmaction2/configs/_base_/default_runtime.py'

# ==========================================================
# ✅ 模型定义（SlowOnly + Context + TemporalMax）
# ==========================================================
url = ('https://download.openmmlab.com/mmaction/v1.0/recognition/slowonly/'
       'slowonly_imagenet-pretrained-r50_8xb16-8x8x1-steplr-150e_kinetics400-'
       'rgb/slowonly_imagenet-pretrained-r50_8xb16-8x8x1-steplr-150e_'
       'kinetics400-rgb_20220901-df42dc84.pth')

model = dict(
    type='Recognizer3D',
    backbone=dict(
        type='ResNet3dSlowOnly',
        depth=50,
        pretrained=url,               # ✅ Kinetics700 预训练
        pretrained2d=False,
        lateral=False,
        num_stages=4,
        conv1_kernel=(1, 7, 7),
        conv1_stride_t=1,
        pool1_stride_t=1,
        spatial_strides=(1, 2, 2, 1),
        norm_cfg=dict(type='BN3d', requires_grad=True),

        # ✅ Non-local Context 模块
        non_local=((0, 0, 0),
                   (1, 0, 1, 0),
                   (1, 0, 1, 0, 1, 0),
                   (0, 0, 0)),
        non_local_cfg=dict(
            sub_sample=True,
            use_scale=True,
            norm_cfg=dict(type='BN3d', requires_grad=True),
            mode='embedded_gaussian'),


    ),

    cls_head=dict(
        type='I3DHead',
        in_channels=2048,
        num_classes=101,               # ✅ 改为 UCF101 的类别数
        spatial_type='avg',
        dropout_ratio=0.5,
        average_clips='prob',
        loss_cls=dict(type='CrossEntropyLoss', loss_weight=1.0)
    ),

    data_preprocessor=dict(
        type='ActionDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        format_shape='NCTHW'
    )
)

# ==========================================================
# ✅ 数据集定义（UCF101）
# ==========================================================
dataset_type = 'VideoDataset'
data_root = '/data/yxz/mmaction2/data/ucf101/videos/UCF-101'
data_root_val = '/data/yxz/mmaction2/data/ucf101/videos/UCF-101'

ann_file_train = '/data/yxz/mmaction2/data/ucf101/ucf101_train_split_1_videos.txt'
ann_file_val   = '/data/yxz/mmaction2/data/ucf101/ucf101_val_split_1_videos.txt'
ann_file_test  = '/data/yxz/mmaction2/data/ucf101/ucf101_val_split_2_videos.txt'

file_client_args = dict(io_backend='disk')

# ==========================================================
# ✅ 数据 pipeline
# ==========================================================
train_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(type='SampleFrames', clip_len=8, frame_interval=8, num_clips=1),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='MultiScaleCrop',
         input_size=224, scales=(1, 0.8),
         random_crop=True, max_wh_scale_gap=0),
    dict(type='Resize', scale=(224, 224), keep_ratio=False),
    dict(type='Flip', flip_ratio=0.5),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs')
]

val_pipeline = [
    dict(type='DecordInit', **file_client_args),
    dict(type='SampleFrames', clip_len=8, frame_interval=8, num_clips=1, test_mode=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='CenterCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCTHW'),
    dict(type='PackActionInputs')
]
test_pipeline = val_pipeline

# ==========================================================
# ✅ dataloader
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
        pipeline=train_pipeline
    )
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
        test_mode=True
    )
)
test_dataloader = val_dataloader

# ==========================================================
# ✅ 评价指标
# ==========================================================
val_evaluator = dict(
    type='AccMetric',
    metric_list=('top_k_accuracy', 'mean_class_accuracy')
)
test_evaluator = val_evaluator

# ==========================================================
# ✅ 训练配置
# ==========================================================
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=50, val_begin=1, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ==========================================================
# ✅ 优化器 & 学习率策略
# ==========================================================
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=True,
        begin=0,
        end=5),
    dict(
        type='MultiStepLR',
        begin=0,
        end=50,
        by_epoch=True,
        milestones=[30, 40],
        gamma=0.1)
]

optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=1e-4),
    clip_grad=dict(max_norm=40, norm_type=2)
)

# ==========================================================
# ✅ 默认 hook & 自动学习率缩放
# ==========================================================
default_hooks = dict(checkpoint=dict(max_keep_ckpts=2))
auto_scale_lr = dict(enable=False, base_batch_size=128)
