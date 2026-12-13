# NVIDIA Jetson AGX Orin - Model Preparation

The experiments use pre-quantized GGUF models (Q8_0)
executed through llama.cpp with CUDA acceleration.

## Qwen2.5-3B-Instruct

https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF

Required file:
- qwen2.5-3b-instruct-q8_0.gguf

## Qwen2.5-7B-Instruct

https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF

Required files:
- qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf
- qwen2.5-7b-instruct-q8_0-00002-of-00003.gguf
- qwen2.5-7b-instruct-q8_0-00003-of-00003.gguf

## Qwen2.5-14B-Instruct

https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF

Required files:
- qwen2.5-14b-instruct-q8_0-00001-of-00004.gguf
- qwen2.5-14b-instruct-q8_0-00002-of-00004.gguf
- qwen2.5-14b-instruct-q8_0-00003-of-00004.gguf
- qwen2.5-14b-instruct-q8_0-00004-of-00004.gguf

## Mistral-7B-Instruct-v0.3

https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF

Required file:
- Mistral-7B-Instruct-v0.3-Q8_0.gguf

## Llama-2-7B-Chat

https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF

Required file:
- llama-2-7b-chat.Q8_0.gguf

## Notes

All shards of split GGUF models must be downloaded
and stored in the same model directory.

Model weights are not redistributed in this repository.
Refer to the original model licenses before use.
