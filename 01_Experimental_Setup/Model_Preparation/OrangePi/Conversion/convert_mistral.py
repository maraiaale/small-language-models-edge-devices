from pathlib import Path
from rkllm.api import RKLLM
import os

modelpath = str(Path.home() / "models/Mistral-7B-v0.3-llama")
savepath = str(Path.home() / "convert/Mistral-7B-Instruct-v0.3_W8A8_RK3588.rkllm")
dataset = str(Path.home() / "convert/data/data_quant.json")

llm = RKLLM()

ret = llm.load_huggingface(model=modelpath, model_lora=None, device='cpu',
                           dtype='bfloat16', custom_config=None, load_weight=True)
if ret != 0:
    print('Load model failed!')
    exit(ret)

ret = llm.build(do_quantization=True, optimization_level=1, quantized_dtype='W8A8',
                quantized_algorithm='normal', target_platform='RK3588',
                num_npu_core=3, extra_qparams=None, dataset=dataset,
                hybrid_rate=0, max_context=4096)
if ret != 0:
    print('Build model failed!')
    exit(ret)

ret = llm.export_rkllm(savepath)
if ret != 0:
    print('Export model failed!')
    exit(ret)
print('Done:', savepath)
