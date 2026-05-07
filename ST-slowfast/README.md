# ST-SlowFast

This repository contains the code, configuration files, and model weights for **ST-SlowFast: Adaptive Spatiotemporal Feature Fusion and Spatial Location Mapping Network for Video Behavior Recognition**.

## Contents

```text
ST-SlowFast/
├── configs/
│   ├── _base_/
│   ├── AVA/
│   ├── detection/
│   ├── hmdb51-ucf101/
│   ├── localization/
│   ├── multimodal/
│   ├── Ours-SelfMade/
│   ├── recognition/
│   └── UCF101/
│
├── weights/
│   ├── AVA/
│   ├── HMDB51/
│   ├── Model Efficiency Evaluation/
│   ├── ours/
│   └── ucf101/
```

## Description

`configs/` contains configuration files for different datasets and tasks, including AVA, UCF101, HMDB51, detection, localization, recognition, multimodal experiments, and our self-built dataset.

`weights/` contains trained model weights and files related to model efficiency evaluation.

`Ours-SelfMade/` and `weights/ours/` correspond to our self-built PowerAct dataset.

`AVA/`, `UCF101/`, and `HMDB51/` correspond to experiments on public datasets.

## Citation

If this repository is helpful for your research, please cite our paper:

```bibtex
@article{yu2026stslowfast,
  title={ST-SlowFast: Adaptive Spatiotemporal Feature Fusion and Spatial Location Mapping Network for Video Behavior Recognition},
  author={Yu, Feng and Gao, Yihan and Yang, Xuezhou and Liu, Li and Jiang, Minghua and Wang, Bo},
  year={2026}
}
```
