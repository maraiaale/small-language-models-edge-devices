#!/usr/bin/env python3
from pathlib import Path
import os, sys, json, time, shutil, hashlib, datetime, faulthandler
import importlib.metadata as md

MODEL = str(Path.home() / "models/Llama-2-7b-chat-hf-clean")
DATASET = str(Path.home() / "convert/data/data_quant_llama2_en32_clean.json")
OUT_DIR = str(Path.home() / "convert-llama2/out")
STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT = f"{OUT_DIR}/Llama-2-7b-chat_W8A8_RK3588_tk123_clean_{STAMP}.rkllm"

MIN_C_FREE_GIB = 15
MIN_HOME_FREE_GIB = 40
MIN_OUT_BYTES = 6 * 2**30

faulthandler.enable(open(str(Path.home() / f"convert-llama2/logs/fault_{STAMP}.log"), "w"))

def log(*a):
    print(datetime.datetime.now().isoformat(timespec="seconds"), *a, flush=True)

def die(msg):
    log("ERRORE:", msg)
    sys.exit(1)

def free_gib(path):
    return shutil.disk_usage(path).free / 2**30

def preflight():
    ver = md.version("rkllm-toolkit")
    log("rkllm-toolkit", ver)
    if ver != "1.2.3":
        die(f"versione {ver} != 1.2.3")

    for p in (MODEL, DATASET):
        if not os.path.exists(p):
            die(f"manca {p}")

    d = json.load(open(DATASET))
    if len(d) != 32 or not all("input" in r and "target" in r for r in d):
        die("dataset inatteso")

    if any(r["input"].startswith("<s>") or r["target"].endswith("</s>") for r in d):
        die("il dataset contiene ancora <s> o </s>")

    if os.path.exists(OUTPUT):
        die("output esiste già")

    c = free_gib("/mnt/c")
    h = free_gib(OUT_DIR)
    log(f"C: libero {c:.1f} GiB | home libero {h:.1f} GiB")

    if c < MIN_C_FREE_GIB:
        die(f"C: ha meno di {MIN_C_FREE_GIB} GiB liberi")
    if h < MIN_HOME_FREE_GIB:
        die(f"home ha meno di {MIN_HOME_FREE_GIB} GiB liberi")

def main():
    preflight()
    from rkllm.api import RKLLM

    llm = RKLLM()

    log("load_huggingface")
    ret = llm.load_huggingface(
        model=MODEL,
        model_lora=None,
        device="cpu",
        dtype="bfloat16",
        custom_config=None,
        load_weight=True
    )
    if ret != 0:
        die(f"load_huggingface ret={ret}")

    log("build")
    t0 = time.time()
    ret = llm.build(
        do_quantization=True,
        optimization_level=1,
        quantized_dtype="W8A8",
        quantized_algorithm="normal",
        target_platform="RK3588",
        num_npu_core=3,
        extra_qparams=None,
        dataset=DATASET,
        hybrid_rate=0,
        max_context=4096
    )

    log(f"build ret={ret} in {(time.time()-t0)/60:.1f} min")
    if ret != 0:
        die(f"build ret={ret}")

    log("export ->", OUTPUT)
    ret = llm.export_rkllm(OUTPUT)
    log("export ret =", ret)

    if ret != 0:
        die(f"export ret={ret}")

    size = os.path.getsize(OUTPUT)
    log("dimensione:", size)

    if size < MIN_OUT_BYTES:
        die("file troppo piccolo: export incompleto")

    h = hashlib.sha256()
    with open(OUTPUT, "rb") as f:
        for ch in iter(lambda: f.read(1 << 24), b""):
            h.update(ch)

    json.dump(
        {"size": size, "sha256": h.hexdigest()},
        open(OUTPUT + ".done", "w")
    )

    log("COMPLETATO sha256", h.hexdigest())

if __name__ == "__main__":
    main()
