_base_ = ['/data/yxz/mmaction2/configs/Ours-SelfMade/compare_slowfast_pre_k400_4x16x1_ResNet50_with_context_config.py']

model = dict(
    roi_head=dict(
        bbox_roi_extractor=dict(with_global=True),
        bbox_head=dict(in_channels=4608)))
