# FFTGate

**Fast Fourier Transform Gated Activation Function (FFTGate)**

[Emeka Ndupuechi and Christian Beecks · Information Fusion, 129 (2026), 103987](https://doi.org/10.1016/j.inffus.2025.103987)

## 📄 Citation

If you use FFTGate in your research, please cite:

```bibtex
@article{ndupuechi2026fftgate,
  title   = {Fast Fourier Transform Gated Activation Function ({FFTGate})},
  author  = {Ndupuechi, Emeka and Beecks, Christian},
  journal = {Information Fusion},
  volume  = {129},
  pages   = {103987},
  year    = {2026},
  doi     = {10.1016/j.inffus.2025.103987}
}
```

## Overview

FFTGate is a novel activation function that incorporates temporal and spectral information from neuron activation histories into the activation process.

Specifically, FFTGate first computes an FFT-based gating signal using current neuron pre-activation inputs and spectral features extracted from decayed temporal activation histories of length $T$. Then it uses the computed FFT-based gating signal to adaptively modulate the current neuron pre-activation inputs, thereby enabling networks to adapt more effectively to evolving activation patterns and improve generalization.


## Architecture

<p align="center">
  <img src="Figures/fftgate_architecture.svg" width="550" alt="Overview of the proposed FFTGate framework">
</p>


## 📁 Repository Structure

| Directory | Contents |
| --- | --- |
| [AblationStudy](AblationStudy/) | Ablation studies on CIFAR-100 using VGG16 to analyze (i) the effect of [individual FFTGate components](AblationStudy/FFTGate_vs_Components/VGG16_Cifar100/) and (ii) the effect of varying [FFTGate's temporal activation history window length $T$](AblationStudy/FFTGate_vs_T-T8_T16_T32_T64_T128_T256_T512/VGG16_Cifar100/) on model performance, and corresponding results including training and test logs. |
| [CIFAR](CIFAR/) | Image classification experiments using VGG16 on [CIFAR-10](CIFAR/CIFAR10/VGG16/) and [CIFAR-100](CIFAR/CIFAR100/), and corresponding results including training and test logs. |
| [Comparative_Study/Results](Comparative_Study/Results/) | Results of comparative evaluation against state-of-the-art activation functions, ablation studies, gradient signal-to-noise ratio analysis, and [training and inference efficiency analyses](Comparative_Study/Results/ComplexityandEfficiencyAnalysis/), including comparison plots. |
| [Figures](Figures/) | Overview of the proposed FFTGate framework. |
| [IWSLT](IWSLT/) | Neural machine translation experiments using a Transformer on IWSLT'13 for [English to French](IWSLT/EN-FR/) and [French to English](IWSLT/FR-EN/), and corresponding results including training and test logs and [comparison plots](Comparative_Study/Results/IWSLT/). |
| [ImageNet](ImageNet/) | Image classification experiments using ConvNeXtV1-Atto on ImageNet-1K, and corresponding results including training and test logs and comparison plots. |
| [Kaggle_Dataset/Seq2Seq_FFTGate_DE_EN](Kaggle_Dataset/Seq2Seq_FFTGate_DE_EN/) | German to English neural machine translation experiments using a [Seq2Seq model](Kaggle_Dataset/Seq2Seq_FFTGate_DE_EN/FFTGate_Seq2Seq_DE_EN.py) on the Kaggle dataset, [FFTGate implementation](Kaggle_Dataset/Seq2Seq_FFTGate_DE_EN/activation/FFTGate.py), and corresponding results including experiment logs and BLEU scores. |


## 📊 Classification Results

### CIFAR-10 and CIFAR-100

Comparison of Top-1 test accuracy (%) on CIFAR-10 and CIFAR-100 using VGG16 with state-of-the-art, recently proposed, and the proposed FFTGate activation functions. Results are reported as mean ± standard deviation over five runs (Table 1 of the paper).

| Activation function | CIFAR-10 | CIFAR-100 |
| --- | ---: | ---: |
| Sigmoid | 87.69 ± 0.49 | 37.75 ± 0.59 |
| Tanh | 90.49 ± 0.11 | 58.43 ± 0.38 |
| Elliott | 87.94 ± 0.49 | 33.20 ± 0.97 |
| ReLU | 92.84 ± 0.19 | 67.47 ± 0.44 |
| LReLU | 91.09 ± 0.09 | 65.72 ± 0.14 |
| PReLU | 92.19 ± 0.08 | 65.26 ± 0.40 |
| ELU | 88.55 ± 1.17 | 51.35 ± 3.01 |
| SELU | 92.25 ± 0.28 | 64.55 ± 0.43 |
| GELU | 92.40 ± 0.09 | 67.25 ± 0.38 |
| CELU | 88.11 ± 0.14 | 55.78 ± 0.69 |
| Softplus | 92.69 ± 0.20 | 67.70 ± 0.19 |
| Swish | 92.32 ± 0.20 | 66.05 ± 0.82 |
| ABReLU | 92.36 ± 0.15 | 66.95 ± 0.09 |
| LiSHT | 89.83 ± 0.28 | 58.87 ± 0.81 |
| SRS | 92.06 ± 0.26 | 58.22 ± 1.09 |
| Mish | **92.85** ± 0.25 | **68.13** ± 0.40 |
| PAU | 92.00 ± 0.26 | 64.14 ± 0.62 |
| PDELU | 92.80 ± 0.13 | 67.92 ± 0.32 |
| **FFTGate** | **92.92** ± 0.03 | **68.87** ± 0.57 |

FFTGate improves mean Top-1 test accuracy on CIFAR-100 by 0.74 percentage points over Mish, the best-performing baseline activation function.

### ImageNet-1K

Comparison of Top-1 test accuracy (%) on ImageNet-1K using ConvNeXtV1-Atto with state-of-the-art, recently proposed, and the proposed FFTGate activation functions.

| Activation function | Best | Last |
| --- | ---: | ---: |
| ReLU | 55.61 | 55.61 |
| GELU | **57.66** | **57.66** |
| TanhExp | 56.38 | 56.38 |
| GEGLU | 57.00 | 57.00 |
| **FFTGate** | **58.02** | **58.02** |

FFTGate improves Top-1 test accuracy on ImageNet-1K by 0.36 percentage points over GELU, the best-performing baseline activation function.


## 🌐 Neural Machine Translation Results

### IWSLT’13 English to French and French to English

Comparison of BLEU scores on IWSLT’13 using a Transformer with state-of-the-art, recently proposed, and the proposed FFTGate activation functions.

| Activation function | EN → FR | FR → EN |
| --- | ---: | ---: |
| ReLU | **36.66** | **36.32** |
| GELU | 36.58 | 36.12 |
| TanhExp | 36.35 | 35.77 |
| GEGLU | 35.52 | 35.28 |
| **FFTGate** | **37.54** | **37.40** |

FFTGate improves BLEU scores over ReLU, the best-performing baseline activation function, by 0.88 BLEU for English to French and 1.08 BLEU for French to English.

### Kaggle German to English

Comparison of BLEU scores on German to English neural machine translation using a Seq2Seq model with state-of-the-art, recently proposed, and the proposed FFTGate activation functions. Results are reported as mean ± standard deviation over five runs.

| Activation function | DE → EN |
| --- | ---: |
| Sigmoid | 14.59 ± 0.47 |
| Tanh | **20.93** ± 0.91 |
| Elliott | 14.49 ± 0.96 |
| ReLU | 18.88 ± 0.86 |
| LReLU | 18.89 ± 0.82 |
| PReLU | 20.04 ± 0.98 |
| ELU | 19.40 ± 1.33 |
| SELU | 20.85 ± 0.64 |
| GELU | 18.75 ± 1.83 |
| CELU | 18.71 ± 0.55 |
| Softplus | 16.78 ± 0.84 |
| Swish | 19.51 ± 0.97 |
| ABReLU | 17.55 ± 0.63 |
| LiSHT | 20.39 ± 0.93 |
| SRS | 20.66 ± 0.78 |
| Mish | 19.56 ± 1.15 |
| PAU | 20.11 ± 1.24 |
| PDELU | 19.07 ± 0.95 |
| **FFTGate** | **23.87** ± 0.74 |

FFTGate improves the mean BLEU score over Tanh, the best-performing baseline activation function, by 2.94 BLEU.


## 🧪 Ablation Results

Both ablation studies are conducted on CIFAR-100 using VGG16. **Best** and **Last** denote the Top-1 test accuracy (%) at the best and final epochs of each experiment, respectively.

### Effect of Varying the Temporal Activation History Window Length $T$

| Temporal activation history window length $T$ | Best | Last |
| ---: | ---: | ---: |
| 8 | 67.20 | 66.81 |
| 16 | 68.72 | 68.24 |
| 32 | 69.10 | 68.78 |
| **64** | **69.55** | **69.18** |
| 128 | 69.11 | 69.04 |
| 256 | 69.03 | 68.84 |
| 512 | 68.94 | 68.33 |


### Effect of FFTGate Components

Each component was incrementally added to evaluate its effect on both the best and final test accuracies.

| Variant | Best | Last |
| --- | ---: | ---: |
| No FFT-based gating, $x\sigma(x)$ | 65.33 | 64.94 |
| No FFT-based suppression term, $x\sigma(\gamma_1 x)$ | 67.12 | 66.51 |
| Base FFTGate | 67.62 | 67.39 |
| + Residual smoothing | 67.90 | 67.18 |
| + James–Stein smoothing | 68.61 | 68.33 |
| + Adaptive target regularization | 68.70 | 68.28 |
| **+ Temporal activation history decay (full FFTGate)** | **69.55** | **69.18** |

The full FFTGate configuration improves Top-1 test accuracy by 1.93 percentage points over Base FFTGate at the best epoch.


## ⚡ Training and Inference Efficiency

The training and inference efficiency of FFTGate with a temporal activation history window length of $T=32$ is compared against four baseline activation functions using a Transformer on IWSLT’13. All experiments are conducted using an NVIDIA GeForce RTX 4080 SUPER GPU with 16 GB of VRAM, PyTorch 2.2.0, and CUDA 12.1. Throughput is measured in millions of tokens per second.

### Training

Comparison of training runtime per epoch, peak GPU memory, and throughput.

| Activation function | Runtime (s/epoch) EN → FR | Runtime (s/epoch) FR → EN | Peak VRAM (MB) EN → FR | Peak VRAM (MB) FR → EN | Throughput EN → FR | Throughput FR → EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU | 58.51 | 58.61 | 2622.52 | 2569.00 | 10.67 | 10.65 |
| GELU | 58.66 | 59.79 | 2977.62 | 2934.99 | 10.64 | 10.44 |
| TanhExp | 68.20 | 68.26 | 3518.08 | 3508.26 | 9.15 | 9.14 |
| GEGLU | 89.70 | 89.39 | 4293.92 | 4296.11 | 6.96 | 6.98 |
| **FFTGate** | 89.22 | 87.57 | 3518.80 | 3503.94 | 7.00 | 7.13 |

### Inference

Comparison of average inference latency per batch, peak GPU memory, and throughput.

| Activation function | Latency (ms/batch) EN → FR | Latency (ms/batch) FR → EN | Peak VRAM (MB) EN → FR | Peak VRAM (MB) FR → EN | Throughput EN → FR | Throughput FR → EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU | 19.73 | 20.39 | 1311.86 | 1272.26 | 0.1084 | 0.1314 |
| GELU | 20.32 | 21.60 | 1311.86 | 1272.26 | 0.1082 | 0.1280 |
| TanhExp | 21.81 | 23.39 | 1312.65 | 1272.23 | 0.0951 | 0.1210 |
| GEGLU | 44.74 | 49.33 | 2131.78 | 2101.21 | 0.0526 | 0.0612 |
| **FFTGate** | 26.96 | 27.24 | 1334.90 | 1305.34 | 0.0849 | 0.1010 |

For French to English, FFTGate reduces inference latency from 49.33 to 27.24 ms per batch compared with GEGLU. ReLU remains the fastest of the evaluated activation functions in both directions.

