_base_ = ['/home/user/yxz/mmaction2/configs/Ours/compare_slowonly_pre_k700_ResNet50_with_context_temporalmax_8x8x1.py']

model = dict(
    roi_head=dict(
        bbox_roi_extractor=dict(with_global=True, temporal_pool_mode='max'),
        bbox_head=dict(in_channels=4096, mlp_head=True)))
