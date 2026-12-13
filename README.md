# Small Language Models on Edge Devices
## A Study of Robustness and Computational Efficiency

## 1. Overview

This project investigates the performance and robustness of Small Language Models (SLMs) running on two embedded platforms: Orange Pi 5 Plus and NVIDIA Jetson AGX Orin.

The experimental work focuses on:

- Inference performance on NPU and GPU accelerators.
- Evaluation of generated responses.
- System call and driver analysis.
- Driver-level fault injection.
- Effects of injected delays on model loading, inference and response quality.
- Comparison of model and platform behavior under fault conditions.

The repository contains benchmark scripts, experimental datasets, fault injection scripts, collected data, analysis tools and figures.

## 2. Experimental Platforms

| Feature | Orange Pi 5 Plus | NVIDIA Jetson AGX Orin |
|---|---|---|
| SoC | Rockchip RK3588 | NVIDIA Tegra Orin |
| Accelerator | Rockchip NPU | NVIDIA GPU |
| Memory | 16 GB | 64 GB |
| Operating system | Ubuntu 22.04.5 | Jetson Linux R36.4.7 |
| Kernel | 5.10.160 | 5.15.148 |
| Inference framework | RKLLama / RKLLM | llama.cpp |
| Model format | RKLLM | GGUF |
| Quantization | W8A8 | Q8_0 |

## 3. Language Models

| Model | Orange Pi | Jetson Orin |
|---|---|---|
| Qwen2.5-3B-Instruct | W8A8 | Q8_0 |
| Qwen2.5-7B-Instruct | W8A8 | Q8_0 |
| Qwen2.5-14B-Instruct | - | Q8_0 |
| Mistral-7B-Instruct-v0.3 | W8A8 | Q8_0 |
| Llama-2-7B-Chat | W8A8 | Q8_0 |

All the models listed above were used for baseline experiments on their respective platforms. Fault injection experiments were performed using Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3.

Model weights are not included in the repository.

Download links, conversion scripts and calibration data are available in:

- [Orange Pi model preparation](01_Experimental_Setup/Model_Preparation/OrangePi/)
- [Jetson Orin model preparation](01_Experimental_Setup/Model_Preparation/Jetson_Orin/)

## 4. Datasets

Two question-answering datasets were used:

- **ASQA:** ambiguous questions requiring long-form answers covering different interpretations.
- **SQuAD 2.0:** context-based question answering. Only answerable questions were selected for these experiments.

The selected questions and reference answers are available in [Datasets](01_Experimental_Setup/Datasets/), with separate subsets for baseline and fault injection experiments.

## 5. Experimental Methodology

### 5.1 Baseline

Baseline experiments measure inference performance and response quality without fault injection.

| Parameter | Value |
|---|---|
| Questions per dataset | 10 |
| Repetitions per question | 30 |
| Temperature | 0.3, 0.5, 0.7 |
| Top-p | 0.9 |
| Maximum generated tokens (ASQA) | 768 |
| Maximum generated tokens (SQuAD 2.0) | 64 |

A total of 54 experimental configurations were evaluated, corresponding to 16,200 observations.

Scripts, measurements, quality metrics and figures are available in [02_Baseline](02_Baseline/).

### 5.2 Driver Scanning

System tracing was used to identify driver operations involved in model loading and inference.

The collected data include system calls, file descriptors, kernel messages and driver-related operations. These measurements support the selection of fault injection targets.

See [Driver Scanning](01_Experimental_Setup/Driver_Scanning/).

### 5.3 First Fault Injection Campaign

The first campaign evaluates the effects of timing faults injected into selected driver functions on both platforms.

| Parameter | Value |
|---|---|
| Models | Qwen2.5-7B, Mistral-7B |
| Datasets | ASQA, SQuAD 2.0 |
| Temperature | 0.3 |
| Injected delays | 0.5, 3, 25, 65 s |
| Planned repetitions per configuration | 10 |
| Questions per dataset | 1 |

Faults target driver operations involved in model loading and inference, including interrupt handling.

Control experiments without injected faults provide reference measurements.

The analysis distinguishes completed executions, actual injections, crashes and interrupted experiments. A target that is not activated during an execution is not considered evidence of fault tolerance.

- [Experimental scripts and raw results](03_Fault_Injection/First_Campaign/)
- [Analysis and figures](04_Fault_Injection_Analysis/First_Campaign/)

### 5.4 Second Fault Injection Campaign

The second campaign focuses on interrupt-related faults on Orange Pi.

A 25-second delay is injected at different points during inference to investigate the effects of fault timing on prefill, decoding and response quality.

Both models and datasets are considered. The zero-offset configuration reuses the corresponding results from the first campaign.

- [Experimental scripts and raw results](03_Fault_Injection/Second_Campaign/)
- [Analysis and figures](04_Fault_Injection_Analysis/Second_Campaign/)

## 6. Evaluation Metrics

### Performance

| Metric | Description |
|---|---|
| TTFT | Time to First Token |
| Total latency | Total response generation time |
| TGS | Generation rate |
| Model loading time | Time required to load the model |
| Output length | Number of generated tokens or chunks |

Memory usage, CPU utilization and temperature are also collected where available.

TGS is measured using generation chunks on Orange Pi and tokens on Jetson Orin. The two measurements are therefore not directly equivalent.

### Response Quality

| Metric | Description |
|---|---|
| ROUGE-1 | Unigram overlap |
| ROUGE-2 | Bigram overlap |
| ROUGE-L | Longest common subsequence |
| BERTScore F1 | Semantic similarity |
| ROUGE-Lsum | ASQA long-form answer evaluation |
| Disambig-F1 | ASQA disambiguation quality |
| DR | ASQA combined score |
| Exact Match | SQuAD answer matching |
| Token F1 | SQuAD token-level overlap |

BERTScore uses RoBERTa-large. ASQA-specific metrics are calculated using the official ASQA scoring implementation.

### Timing Amplification Factor

The timing amplification factor measures the execution-time variation relative to control experiments, normalized by the injected delay and the number of relevant injections.

Model loading and inference are analyzed separately. The analysis accounts for differences in output length and nominal timing variability where applicable.

### Failure Modes

The analysis considers five outcome categories:

- System crash.
- Detected error.
- Silent Data Corruption (SDC).
- Timing degradation.
- Masked fault.

SDC is identified through response-quality degradation relative to control experiments or abnormal generated outputs.

Kernel panic evidence is available in [Experimental Evidence](03_Fault_Injection/Experimental_Evidence/), including Orange Pi serial logs and Jetson Orin persistent kernel logs.

## 7. Repository Structure

```text
.
|-- 01_Experimental_Setup/
|   |-- Datasets/
|   |-- Driver_Scanning/
|   `-- Model_Preparation/
|
|-- 02_Baseline/
|   |-- OrangePi/
|   |-- Jetson_Orin/
|   `-- Analysis/
|
|-- 03_Fault_Injection/
|   |-- Injector/
|   |-- First_Campaign/
|   |-- Second_Campaign/
|   `-- Experimental_Evidence/
|
|-- 04_Fault_Injection_Analysis/
|   |-- Common/
|   |-- First_Campaign/
|   |   |-- Scripts/
|   |   |-- Results/
|   |   `-- Figures/
|   `-- Second_Campaign/
|       |-- Scripts/
|       |-- Results/
|       `-- Figures/
|
|-- requirements.txt
|-- requirements-scoring.txt
|-- README.md
|-- FILES.md
|-- .gitignore
`-- .gitattributes
```

| Directory | Contents |
|---|---|
| 01_Experimental_Setup | Datasets, driver traces and model preparation |
| 02_Baseline | Benchmark scripts, baseline measurements, metrics and figures |
| 03_Fault_Injection | Experiment automation, raw data and failure evidence |
| 04_Fault_Injection_Analysis | Analysis scripts, calculated metrics and figures |

See [FILES.md](FILES.md) for a detailed description of the scripts and data.

## 8. Requirements and Installation

### Offline Analysis

The archived results and quality metrics can be used to regenerate figures without access to the embedded platforms.

Python 3.11.7 was used for offline verification.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the analysis dependencies:

```bash
python -m pip install -r requirements.txt
```

### NLP Scoring

To recalculate response-quality metrics:

```bash
python -m pip install -r requirements-scoring.txt
```

Additional pretrained evaluation models are required, including RoBERTa-large and the ASQA question-answering checkpoint.

Model weights are not included.

The ASQA scoring implementation is available in [asqa_official](02_Baseline/Analysis/asqa_official/).

### Hardware Experiments

| Component | Experimental version |
|---|---|
| RKLLama | 0.0.72 |
| RKLLM | 1.2.3 |
| Rockchip NPU driver | 0.9.8 |
| llama.cpp | b10759 |
| CUDA | 12.6 |

Running new experiments requires access to the corresponding board. Local paths, model locations, permissions and hardware settings must be adapted before running the scripts.

Model conversion scripts use the current user's home directory for models, calibration data and output files.

### Fault Injection Framework

Fault injection experiments use the [AI Fault Injection Framework](https://github.com/dessertlab/ai_fi_framework) developed by the DESSERT laboratory.

Information about the experimental versions is available in [Injector](03_Fault_Injection/Injector/).

The injector source code and compiled kernel modules are not included.

**Note:** Fault injection experiments may cause kernel panics and system reboots. Run them only on dedicated experimental systems.

## 9. Reproducing the Results

Run the following commands from the repository root.

New results are saved in `Generated_Results/` without overwriting the archived results.

### Baseline Figures

```bash
python 02_Baseline/Analysis/genera_boxplot_metriche_baseline_v5.py
```

### First Campaign - Orange Pi Timing Analysis

```bash
python 04_Fault_Injection_Analysis/First_Campaign/Scripts/Comparative/09_delta_fi.py orange 03_Fault_Injection/First_Campaign/OrangePi/Raw_Results --out Generated_Results/Delta_Orange
```

### First Campaign - Jetson Orin Timing Analysis

```bash
python 04_Fault_Injection_Analysis/First_Campaign/Scripts/Comparative/09_delta_fi.py orin 03_Fault_Injection/First_Campaign/Jetson_Orin/Raw_Results --out Generated_Results/Delta_Orin
```

Archived server logs are selected independently of filesystem modification timestamps.

### Comparative Timing Figures

```bash
python 04_Fault_Injection_Analysis/First_Campaign/Scripts/Comparative/16_plot_delta_scala.py Generated_Results/Delta_Orange Generated_Results/Delta_Orin --scala 0.01 20 --out Generated_Results/Comparative_Delta
```

### Failure Mode Analysis

```bash
python 04_Fault_Injection_Analysis/First_Campaign/Scripts/Comparative/12_failure_mode_qualita.py Generated_Results/Delta_Orange Generated_Results/Delta_Orin 04_Fault_Injection_Analysis/First_Campaign/Results --out Generated_Results/Failure_Mode
```

### First Campaign - Orange Pi Quality and Timing Figures

```bash
python 04_Fault_Injection_Analysis/First_Campaign/Scripts/OrangePi/grafici_orange_result_fi_primachiamata.py
```

### First Campaign - Jetson Orin Quality and Timing Figures

```bash
python 04_Fault_Injection_Analysis/First_Campaign/Scripts/Jetson_Orin/orin_fi_grafici_NO_BASELINE.py --plot
```

### Second Campaign - SDC Analysis

```bash
python 04_Fault_Injection_Analysis/Second_Campaign/Scripts/17_campagna_punti_barre.py 03_Fault_Injection/Second_Campaign/OrangePi/Raw_Results 04_Fault_Injection_Analysis/First_Campaign/Results --metriche-seconda 04_Fault_Injection_Analysis/Second_Campaign/Results/Metrics/METRICHE_DETTAGLIO_SECONDA_CAMPAGNA.csv --senza-crash --out Generated_Results/Second_Campaign/SDC
```

The `--senza-crash` option excludes runner crash counts from the SDC-focused representation.

### Second Campaign - Timing Amplification

```bash
python 04_Fault_Injection_Analysis/Second_Campaign/Scripts/19_delta_seconda.py 03_Fault_Injection/Second_Campaign/OrangePi/Raw_Results --prima Generated_Results/Delta_Orange --out Generated_Results/Second_Campaign/Delta
```

### Second Campaign - Quality and Timing Figures

```bash
python 04_Fault_Injection_Analysis/Second_Campaign/Scripts/genera_grafici_seconda_irq_TEMPI.py
```

## 10. Results

The repository includes raw measurements, calculated metrics, control experiments, driver traces, failure evidence and 535 PNG figures.

| Figure category | PNG files |
|---|---:|
| Baseline | 97 |
| First campaign - Orange Pi | 100 |
| First campaign - Jetson Orin | 100 |
| First campaign - Comparative timing | 10 |
| Second campaign - Timing amplification | 15 |
| Second campaign - SDC | 1 |
| Second campaign - Quality and timing | 212 |
| **Total** | **535** |

Results and figures are stored in the corresponding experiment and analysis directories.

## 11. Reproducibility and Limitations

The main analysis and plotting workflows were tested using the archived experimental data and quality metrics.

All 535 figures were regenerated during repository preparation. Selected analytical outputs were verified through numerical comparisons and SHA-256 checks.

Minor differences in figure rendering may occur depending on the operating system, fonts and software versions.

The complete NLP scoring workflow and hardware experiments were not repeated during repository preparation.

Personal filesystem paths and network identifiers were anonymized where needed. The modified files were checked against their original copies, but the complete analysis workflow was not rerun after anonymization.

Some experiment scripts retain board-specific paths and require configuration before deployment.

## 12. References and External Projects

- [ASQA](https://github.com/google-research/language/tree/master/language/asqa)
- [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [RKLLM](https://github.com/airockchip/rknn-llm)
- [RKLLama](https://github.com/NotPunchnox/rkllama)
- [BERTScore](https://github.com/Tiiiger/bert_score)
- [AI Fault Injection Framework](https://github.com/dessertlab/ai_fi_framework)

Third-party software, datasets and models remain subject to their respective licenses.
