# HCM-MG: Hierarchical Context Modeling for 3D Human Motion Generation

This repository provides the implementation of **HCM-MG: Hierarchical Context Modeling for 3D Human Motion Generation**.

## Overview

We propose HCM-MG, a framework for text-to-3D human motion generation based on hierarchical context modeling.

HCM-MG adopts a three-stage training pipeline, consisting of three components:

- **HCM-RVQ**: Hierarchical Residual Vector Quantization for learning motion representations.
- **Masked Transformer**: Text-conditioned motion token generation.
- **HCM-SG**: Hierarchical context modeling for motion generation.

We provide two model configurations:

- **HCM-MG**: The complete model with hierarchical context modeling.
- **HCM-MG***: A standalone generation model constructed by combining HCM-RVQ with the Masked Transformer and HCM-SG without HCGM.

Both configurations are evaluated on HumanML3D and KIT-ML.

## Quantitative Results

We evaluate HCM-MG on the HumanML3D and KIT-ML test sets.

± indicates a 95% confidence interval. **Bold** indicates the best result.

### HumanML3D

| Methods |  Top 1 ↑ | Top 2 ↑ | Top 3 ↑ | FID ↓ | MultiModal Dist ↓ | MultiModality ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| TM2T | 0.424±0.003 | 0.618±0.003 | 0.729±0.002 | 1.501±0.017 | 3.467±0.011 | 2.424±0.093 |
| T2M | 0.455±0.003 | 0.636±0.003 | 0.736±0.002 | 1.087±0.021 | 3.347±0.008 | 2.219±0.074 |
| MDM | - | - | 0.611±0.007 | 0.544±0.044 | 5.566±0.027 | **2.799±0.072** |
| MLD | 0.481±0.003 | 0.673±0.003 | 0.772±0.002 | 0.473±0.013 | 3.196±0.010 | 2.413±0.079 |
| MotionDiffuse | 0.491±0.001 | 0.681±0.001 | 0.782±0.001 | 0.630±0.001 | 3.113±0.001 | 1.553±0.042 |
| AMTIDM-Big | 0.512±0.002 | 0.698±0.003 | 0.794±0.002 | 0.254±0.005 | 3.001±0.010 | 1.255±0.068 |
| T2M-GPT | 0.492±0.003 | 0.679±0.002 | 0.775±0.002 | 0.141±0.005 | 3.121±0.009 | 1.831±0.048 |
| ReMoDiffuse | 0.510±0.005 | 0.698±0.006 | 0.795±0.004 | 0.103±0.004 | 2.974±0.016 | 1.795±0.043 |
| MotionGPT | 0.492±0.003 | 0.681±0.003 | 0.778±0.002 | 0.232±0.008 | 3.096±0.008 | 2.008±0.084 |
| MotionGPT-2 | 0.496±0.002 | 0.691±0.003 | 0.782±0.004 | 0.191±0.004 | 3.080±0.013 | 2.137±0.022 |
| Hi-RQCT | 0.505±0.003 | 0.693±0.003 | 0.799±0.003 | 0.079±0.002 | 3.002±0.008 | 2.079±0.070 |
| MotionLLM | 0.515±0.004 | 0.801±0.004 | - | 0.230±0.009 | 2.967±0.020 | 9.908±0.102 |
| MoMask | 0.521±0.002 | 0.713±0.002 | 0.807±0.002 | **0.045±0.002** | 2.958±0.008 | 1.241±0.040 |
| HCM-MG* | 0.524±0.002 | 0.716±0.002 | 0.809±0.001 | 0.082±0.003 | **2.925±0.005** | 1.240±0.033 |
| **HCM-MG** | **0.525±0.003** | **0.719±0.003** | **0.811±0.003** | 0.081±0.003 | 2.929±0.011 | 1.211±0.031 |

### KIT-ML

| Methods |  Top 1 ↑ | Top 2 ↑ | Top 3 ↑ | FID ↓ | MultiModal Dist ↓ | MultiModality ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| TM2T | 0.280±0.005 | 0.463±0.006 | 0.587±0.005 | 3.599±0.153 | 4.591±0.026 | **3.292±0.081** |
| T2M | 0.361±0.005 | 0.559±0.007 | 0.681±0.007 | 3.022±0.107 | 3.488±0.028 | 2.052±0.107 |
| MDM | - | - | 0.396±0.004 | 0.497±0.021 | 9.191±0.022 | 1.907±0.214 |
| MLD | 0.390±0.008 | 0.609±0.008 | 0.734±0.007 | 0.404±0.027 | 3.204±0.027 | 2.192±0.071 |
| MotionDiffuse | 0.417±0.004 | 0.621±0.004 | 0.739±0.004 | 1.954±0.062 | 2.958±0.005 | 0.730±0.013 |
| AMTIDM-Tiny | 0.383±0.006 | 0.587±0.005 | 0.709±0.005 | 0.665±0.033 | 3.337±0.029 | - |
| T2M-GPT | 0.416±0.006 | 0.627±0.006 | 0.745±0.006 | 0.514±0.029 | 3.007±0.023 | 1.570±0.039 |
| ReMoDiffuse | 0.427±0.014 | 0.641±0.004 | 0.765±0.055 | **0.155±0.006** | 2.814±0.012 | 1.239±0.028 |
| Hi-RQCT | 0.420±0.007 | 0.634±0.007 | 0.754±0.007 | 0.313±0.016 | 2.957±0.029 | 2.063±0.066 |
| MoMask | 0.433±0.007 | 0.656±0.005 | 0.781±0.005 | 0.204±0.011 | 2.779±0.022 | 1.131±0.043 |
| HCM-MG* | 0.445±0.005 | 0.664±0.005 | 0.787±0.004 | 0.212±0.013 | 2.750±0.013 | 1.060±0.035 |
| **HCM-MG** | **0.448±0.007** | **0.668±0.006** | **0.787±0.008** | 0.198±0.012 | **2.746±0.022** | 1.092±0.047 |

## Model Zoo

HCM-MG provides two model configurations: **HCM-MG** and **HCM-MG***. Each configuration follows a three-stage training pipeline and contains three separate checkpoints:

1. **HCM-RVQ**
2. **Masked Transformer**
3. **HCM-SG**

The pretrained models for HumanML3D and KIT-ML are listed below.

### HCM-MG

| Dataset | HCM-RVQ | Masked Transformer | HCM-SG |
|:--|:--:|:--:|:--:|
| HumanML3D | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train88.2_human3d.zip) | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train88.2_human3d.zip) | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train88.2_human3d.zip) |
| KIT-ML | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train73.3_kit.zip) | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train73.3_kit.zip) | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train73.3_kit.zip) |

### HCM-MG*

| Dataset | HCM-RVQ | Masked Transformer | HCM-SG |
|:--|:--:|:--:|:--:|
| HumanML3D | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train51.5_human3d.zip) | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train51.5_human3d.zip) | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train51.5_human3d.zip) |
| KIT-ML | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train48.1.3.1_kit.zip) | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train48.1.3.1_kit.zip) | [Download](https://huggingface.co/shhibbnglulul/HCM-MG/blob/main/train48.1.3.1_kit.zip) |

**Note:** HCM-MG* denotes the standalone generation model constructed by combining HCM-RVQ with the Masked Transformer and HCM-SG without HCGM.


## Getting Started

The code implementation and execution pipeline are based on [MoMask](https://github.com/EricGuo5513/momask-codes).

Please refer to the [MoMask repository](https://github.com/EricGuo5513/momask-codes) for detailed instructions on:

- Environment setup
- Dataset preparation
- Model training
- Model evaluation
- Text-to-motion generation

The HCM-MG-specific configurations and execution instructions will be provided in this repository.

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{hcm_mg,
  title={HCM-MG: Hierarchical Context Modeling for 3D Human Motion Generation},
  author={},
  journal={},
  year={}
}
```

## Acknowledgements

We thank the authors of [MoMask](https://github.com/EricGuo5513/momask-codes) for their publicly available implementation, which provides a reference for our codebase.

