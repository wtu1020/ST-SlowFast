_base_ = [
    '/home/user/yxz/mmaction2/configs/Ours/compare_slowfast_pre_k400_ResNet50_temporalmax_focal-alpha3-gamma1_8x8x1_config.py'
]

model = dict(
    roi_head=dict(
        bbox_roi_extractor=dict(temporal_pool_mode='max'),
        bbox_head=dict(focal_alpha=3.0, focal_gamma=1.0)))
