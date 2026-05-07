_base_ = ['/data/yxz/mmaction2/configs/Ours-SelfMade/compare_slowonly_pre_k400_ResNet50_8x8x1_config.py']

url = ('https://download.openmmlab.com/mmaction/v1.0/recognition/slowonly/'
       'slowonly_imagenet-pretrained-r50_16xb16-8x8x1-steplr-150e_kinetics700-'
       'rgb/slowonly_imagenet-pretrained-r50_16xb16-8x8x1-steplr-150e_'
       'kinetics700-rgb_20221013-15b93b10.pth')

model = dict(init_cfg=dict(type='Pretrained', checkpoint=url))
