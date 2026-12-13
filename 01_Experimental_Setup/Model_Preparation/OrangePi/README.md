# Orange Pi 5 Plus - Model Preparation

## Pre-quantized RKLLM models

### Qwen2.5-3B-Instruct

Repository:
https://huggingface.co/c01zaut/Qwen2.5-3B-Instruct-RK3588-1.1.4

Download:
https://huggingface.co/c01zaut/Qwen2.5-3B-Instruct-RK3588-1.1.4/resolve/main/Qwen2.5-3B-Instruct-rk3588-w8a8-opt-0-hybrid-ratio-0.0.rkllm

### Qwen2.5-7B-Instruct

Repository:
https://huggingface.co/amrmantawi/Qwen2.5-7B-Instruct-rk3588-1.2.2

Download:
https://huggingface.co/amrmantawi/Qwen2.5-7B-Instruct-rk3588-1.2.2/resolve/main/Qwen2.5-7B-Instruct-rk3588-w8a8-opt-0-hybrid-ratio-0.0.rkllm

## Locally converted models

- Mistral-7B-Instruct-v0.3
- Llama-2-7B-Chat

The models were converted in a WSL environment using RKLLM Toolkit.

Conversion scripts are provided in Conversion/.
Calibration datasets are provided in Calibration/.

Quantization parameters:
- Quantization: W8A8
- Algorithm: normal
- Target platform: RK3588
- NPU cores: 3
- Optimization level: 1
- Hybrid rate: 0
- Maximum context: 4096

Model weights are not redistributed in this repository.
Refer to the original model licenses before downloading or using them.
