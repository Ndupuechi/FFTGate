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
  <img src="figures/fftgate_architecture.svg" width="750" alt="Overview of the proposed FFTGate framework">
</p>


## Architecture

```mermaid
flowchart TD
    X["Current pre-activation input"] --> M["Mean per channel for the current batch"]
    M --> H["Update activation history over T batches"]
    H --> D["Apply temporal decay"]
    D --> F["Temporal FFT and mean spectral magnitude per channel"]
    F --> G["Sigmoid gate"]
    X --> G
    G --> P["Elementwise multiplication"]
    X --> P
    P --> Y["Activation output"]
```

*Figure 1. FFTGate during training. The FFT operates across successive batches.*

### FFT-based gating

For a pre-activation value $x$ in channel $c$, the activation output is

$$
\operatorname{FFTGate}(x) = x\,\sigma\!\left(\gamma_1 x - \lambda_f \bar{f}_c\right).
$$

Here, $\bar{f}_c$ denotes the average spectral magnitude for channel $c$, and $\sigma$ denotes the sigmoid function. The trainable parameters $\gamma_1$ and $\lambda_f$ control the contributions of the current input and the spectral suppression term, respectively.

## 📁 Repository Structure

| Directory | Contents |
| --- | --- |
| [AblationStudy](AblationStudy/) | VGG16 experiments on CIFAR-100 varying the [FFTGate components](AblationStudy/FFTGate_vs_Components/VGG16_Cifar100/) and [temporal window length](AblationStudy/FFTGate_vs_T-T8_T16_T32_T64_T128_T256_T512/VGG16_Cifar100/). |
| [CIFAR](CIFAR/) | VGG16 experiments on [CIFAR-10](CIFAR/CIFAR10/VGG16/) and [CIFAR-100](CIFAR/CIFAR100/). |
| [Comparative_Study/Results](Comparative_Study/Results/) | Comparative results, ablations, gradient signal-to-noise diagnostics, and [training and inference efficiency analyses](Comparative_Study/Results/ComplexityandEfficiencyAnalysis/). |
| [IWSLT](IWSLT/) | Transformer experiments for [English to French](IWSLT/EN-FR/) and [French to English](IWSLT/FR-EN/). |
| [ImageNet](ImageNet/) | ConvNeXtV1-Atto experiments on ImageNet-1K, training and test logs, and comparison plots. |
| [Kaggle_Dataset/Seq2Seq_FFTGate_DE_EN](Kaggle_Dataset/Seq2Seq_FFTGate_DE_EN/) | German to English [Seq2Seq experiment](Kaggle_Dataset/Seq2Seq_FFTGate_DE_EN/FFTGate_Seq2Seq_DE_EN.py), [FFTGate implementation](Kaggle_Dataset/Seq2Seq_FFTGate_DE_EN/activation/FFTGate.py), and results. |

## 📊 Classification Results

### CIFAR-10 and CIFAR-100

VGG16 Top-1 test accuracy (%) over five runs, reported as mean ± standard deviation. Selected baselines from Table 1 of the paper are shown below.

| Activation function | CIFAR-10 | CIFAR-100 |
| --- | ---: | ---: |
| ReLU | 92.84 ± 0.19 | 67.47 ± 0.44 |
| GELU | 92.40 ± 0.09 | 67.25 ± 0.38 |
| Softplus | 92.69 ± 0.20 | 67.70 ± 0.19 |
| Mish | 92.85 ± 0.25 | 68.13 ± 0.40 |
| **FFTGate** | **92.92 ± 0.03** | **68.87 ± 0.57** |

FFTGate improves mean Top-1 accuracy over Mish by 0.07 percentage points on CIFAR-10 and 0.74 percentage points on CIFAR-100.

### ImageNet-1K

ConvNeXtV1-Atto Top-1 accuracy (%) from Table 3.

| Activation function | Best | Last |
| --- | ---: | ---: |
| ReLU | 55.61 | 55.61 |
| GELU | 57.66 | 57.66 |
| TanhExp | 56.38 | 56.38 |
| GEGLU | 57.00 | 57.00 |
| **FFTGate** | **58.02** | **58.02** |

## 🌐 Neural Machine Translation Results

### Kaggle German to English

The Seq2Seq model with FFTGate achieves **23.87 ± 0.74 BLEU**, a gain of **2.94 BLEU** over Tanh (20.93 ± 0.91), the strongest baseline in Table 2.

### IWSLT’13 English to French and French to English

Best Transformer BLEU scores from Tables 4 and 5.

| Activation function | EN → FR | FR → EN |
| --- | ---: | ---: |
| ReLU | 36.66 | 36.32 |
| GELU | 36.58 | 36.12 |
| TanhExp | 36.35 | 35.77 |
| GEGLU | 35.52 | 35.28 |
| **FFTGate** | **37.54** | **37.40** |

FFTGate improves on ReLU by **0.88 BLEU** for English to French and **1.08 BLEU** for French to English.

## 🧪 Ablation Results

Both studies use VGG16 on CIFAR-100. **Best** and **Last** refer to Top-1 test accuracy (%) at the best and final epochs of each experiment. The main CIFAR comparison above reports averages across five runs.

### Temporal Window Length

| Window length (batches) | Best | Last |
| ---: | ---: | ---: |
| 8 | 67.20 | 66.81 |
| 16 | 68.72 | 68.24 |
| 32 | 69.10 | 68.78 |
| **64** | **69.55** | **69.18** |
| 128 | 69.11 | 69.04 |
| 256 | 69.03 | 68.84 |
| 512 | 68.94 | 68.33 |

A window of 64 batches yields the highest accuracy at both the best and final epochs in this experiment (Table 6).

### Component Ablation Study

Starting from Base FFTGate, each successive row retains the components added in the preceding rows (Table 7).

| Variant | Best | Last |
| --- | ---: | ---: |
| No FFT-based gating, $x\sigma(x)$ | 65.33 | 64.94 |
| No FFT term, $x\sigma(\gamma_1 x)$ | 67.12 | 66.51 |
| Base FFTGate | 67.62 | 67.39 |
| + Residual smoothing | 67.90 | 67.18 |
| + James–Stein smoothing | 68.61 | 68.33 |
| + Target regularization | 68.70 | 68.28 |
| **+ Temporal decay (full FFTGate)** | **69.55** | **69.18** |

## ⚡ Training and Inference Efficiency

The IWSLT’13 Transformer experiments used an NVIDIA GeForce RTX 4080 SUPER GPU with 16 GB of VRAM, PyTorch 2.2.0, and CUDA 12.1. The tables compare FFTGate at $T=32$ with the four baseline activation functions. Throughput is measured in millions of tokens per second.

### Training

Selected results from Table 8.

| Activation | Seconds/epoch EN → FR | Seconds/epoch FR → EN | Peak VRAM (MB) EN → FR | Peak VRAM (MB) FR → EN | Throughput EN → FR | Throughput FR → EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU | 58.51 | 58.61 | 2622.52 | 2569.00 | 10.67 | 10.65 |
| GELU | 58.66 | 59.79 | 2977.62 | 2934.99 | 10.64 | 10.44 |
| TanhExp | 68.20 | 68.26 | 3518.08 | 3508.26 | 9.15 | 9.14 |
| GEGLU | 89.70 | 89.39 | 4293.92 | 4296.11 | 6.96 | 6.98 |
| **FFTGate** | 89.22 | 87.57 | 3518.80 | 3503.94 | 7.00 | 7.13 |

### Inference

Average latency per batch, peak GPU memory, and throughput from Table 9.

| Activation | ms/batch EN → FR | ms/batch FR → EN | Peak VRAM (MB) EN → FR | Peak VRAM (MB) FR → EN | Throughput EN → FR | Throughput FR → EN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU | 19.73 | 20.39 | 1311.86 | 1272.26 | 0.1084 | 0.1314 |
| GELU | 20.32 | 21.60 | 1311.86 | 1272.26 | 0.1082 | 0.1280 |
| TanhExp | 21.81 | 23.39 | 1312.65 | 1272.23 | 0.1015 | 0.1210 |
| GEGLU | 44.74 | 49.33 | 2131.78 | 2101.21 | 0.0526 | 0.0612 |
| **FFTGate** | 26.96 | 27.24 | 1334.90 | 1305.34 | 0.0849 | 0.1010 |

For French to English, FFTGate reduces inference latency from 49.33 to 27.24 ms per batch compared with GEGLU. ReLU remains the fastest of the evaluated activation functions in both directions.

