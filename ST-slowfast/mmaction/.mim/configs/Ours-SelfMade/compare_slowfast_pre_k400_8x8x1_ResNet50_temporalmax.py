_base_ = [
    '/data/yxz/mmaction2/configs/Ours-SelfMade/compare_slowfast_pre_k400_8x8x1_ResNet50_temporalmax_config.py'
]

model = dict(roi_head=dict(bbox_roi_extractor=dict(temporal_pool_mode='max')))
