_base_ = ['/data/yxz/mmaction2/configs/Ours-SelfMade/compare_slowonly_pre_k700_8x8x1_ResNet50_with_context_config.py']

model = dict(
    roi_head=dict(
        bbox_roi_extractor=dict(with_global=True),
        bbox_head=dict(in_channels=4096)))
