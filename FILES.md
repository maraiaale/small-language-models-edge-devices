# Repository File Guide

This document describes the scripts, experimental data and analysis
files included in the repository.

For the experimental methodology and commands used to reproduce
the main results, see [README.md](README.md).

## 1. Experimental Setup

### 01_Experimental_Setup/Datasets/

| Directory | Description |
|---|---|
| Baseline/ | Questions and reference answers used for baseline experiments |
| Fault_Injection/ | Questions and reference answers used for fault injection experiments |

The datasets are stored in JSONL format.

### 01_Experimental_Setup/Driver_Scanning/

| Directory | Description |
|---|---|
| OrangePi/ | Driver traces collected on Orange Pi 5 Plus |
| Jetson_Orin/ | Driver traces collected on Jetson AGX Orin |

These directories contain system call traces, driver observations and
kernel logs used to investigate accelerator-related operations.

### 01_Experimental_Setup/Model_Preparation/

#### OrangePi/

| File or directory | Description |
|---|---|
| README.md | Model preparation and download information |
| Conversion/convert_mistral.py | Converts Mistral to RKLLM format using W8A8 quantization |
| Conversion/convert_llama2_w8a8_v3.py | Converts Llama 2 to RKLLM format using W8A8 quantization |
| Conversion/*.done | Conversion completion record |
| Calibration/data_quant.json | Mistral calibration data |
| Calibration/data_quant_llama2_en32_clean.json | Llama 2 calibration data |

The conversion scripts require RKLLM Toolkit and locally available
source models.

#### Jetson_Orin/

The README contains information about the GGUF models used
with llama.cpp.

Model weights are not included.

## 2. Baseline Experiments

### 02_Baseline/OrangePi/
### 02_Baseline/Jetson_Orin/

Both platforms have separate directories for ASQA and SQuAD 2.0.

| Directory | Description |
|---|---|
| baseline_asqa/ | ASQA baseline experiments |
| baseline_squad/ | SQuAD 2.0 baseline experiments |

Each dataset directory contains experiment scripts and results.

The Bash scripts automate benchmark execution and model-specific
configurations.

The Python benchmark scripts send questions to the inference
framework, collect generated responses and record performance
measurements.

Results are organized by model and temperature.

### 02_Baseline/Analysis/

| File or directory | Description |
|---|---|
| calcola_metriche_baseline.py | Calculates baseline response-quality metrics |
| genera_boxplot_metriche_baseline_v5.py | Generates baseline boxplots |
| risultati_completi/ | Archived baseline metrics |
| plots_boxplot_finali_v5/ | Archived baseline figures |
| asqa_official/ | ASQA evaluation implementation and checkpoint configuration |

The baseline analysis includes 54 raw result CSV files,
162 archived metric CSV files and 97 PNG figures.

### ASQA Evaluation

The asqa_official directory contains the evaluation code
and configuration files required for ASQA-specific scoring.

The pretrained question-answering checkpoint must be obtained
separately.

## 3. Fault Injection Experiments

### 03_Fault_Injection/Injector/

Contains information about the external AI Fault Injection
Framework and the versions used during the experiments.

The injector source code and compiled kernel modules are
available separately from the upstream project.

### 03_Fault_Injection/First_Campaign/OrangePi/

#### Common/

| Script | Description |
|---|---|
| catena_mid.sh | Automates sequences of fault injection experiments |
| catena_q1.sh | Automates single-question fault injection experiments |
| config_fi.sh | Configures fault injection parameters |
| snapshot_sistema.sh | Collects system information and diagnostic data |

#### Mistral/ and Qwen/

Both directories contain model-specific experiment scripts.

| Script | Description |
|---|---|
| catena_notte.sh | Automates extended experiment sequences |
| catena_q1_load.sh | Runs single-question experiments targeting model loading |
| ferma_fi_qwen.sh | Stops experiment-related processes |
| fi_common.sh | Defines model-specific settings and shared functions |
| run_fi_qwen.sh | Main fault injection execution script |
| run_fi_qwen_inner.sh | Internal experiment execution logic |

Some filenames retain the original Qwen naming convention
even in the Mistral directory.

The Common scripts and the corresponding model-specific
scripts must be deployed together according to the original
experiment layout.

The Orange Pi fault injection experiments also use benchmark
scripts from the baseline directories.

#### Raw_Results/

Contains archived experimental data organized by model,
dataset, injection target and delay.

The original experiment directory names are retained to
preserve compatibility with the analysis scripts.

### 03_Fault_Injection/First_Campaign/Jetson_Orin/

#### Common/

| Script or file | Description |
|---|---|
| applica_1q_orin.sh | Configures single-question experiments |
| benchmark_asqa_gpu_interleaved_fi.py | ASQA benchmark client for fault injection |
| benchmark_squad2_gpu_interleaved_fi.py | SQuAD 2.0 benchmark client for fault injection |
| catena_lunga.sh | Automates long-delay experiments |
| catena_q1.sh | Automates single-question experiments |
| catena_q1_load.sh | Automates model-loading experiments |
| config_fi.sh | Configures fault injection parameters |
| ferma_fi_qwen.sh | Stops experiment-related processes |
| prepara_client_fi.sh | Prepares benchmark clients for fault injection |
| snapshot_sistema.sh | Collects system information and diagnostic data |
| LEGGIMI_ORIN.md | Additional experiment instructions |

#### Mistral/ and Qwen/

| Script | Description |
|---|---|
| fi_common.sh | Model-specific configuration and shared functions |
| run_fi_qwen.sh | Main fault injection execution script |
| run_fi_qwen_inner.sh | Internal experiment execution logic |

The original script names are retained.

#### Long_Delay_Orchestrator/

| File | Description |
|---|---|
| orchestra_lunghe.sh | Automates long-delay experiment sequences |
| orchestra.conf | Orchestrator configuration |
| piano.txt | Experiment plan |
| README.md | Additional instructions |

#### Raw_Results/

Contains the archived Jetson Orin experimental measurements,
event logs and selected inference server logs.

### 03_Fault_Injection/Second_Campaign/OrangePi/

The second campaign investigates interrupt-related timing
faults at different points during inference.

#### Mistral/

| File | Description |
|---|---|
| night.sh | Automates Mistral experiment sequences |
| cells.txt | Experiment configuration list |
| cells2.txt | Additional experiment configuration list |
| cells3.txt | Additional experiment configuration list |

#### Qwen/

| File | Description |
|---|---|
| night_qwen.sh | Automates Qwen experiment sequences |
| cells_qwen.txt | Experiment configuration list |

#### Raw_Results/

Contains the archived second-campaign measurements, experiment
configuration records, event logs and interrupt counter snapshots.

The point-zero reference results are obtained from the first
campaign during analysis.

### Experimental Data Files

The following file types are used across the fault injection
campaigns.

| File or directory | Description |
|---|---|
| results/rep_csv/ | Measurements and generated responses for individual repetitions |
| logs/eventi.log | Experiment events and execution status |
| logs/dmesg_injector.log | Kernel messages related to fault injection |
| logs/stats_per_rep/ | System and interrupt counter snapshots |
| llama_server_*.log | Jetson Orin inference server logs |
| README.txt | Experiment configuration information |
| night.log | Experiment runner log |

Not every experiment contains all file types. Missing results
may correspond to interrupted executions or unavailable data.

The repository includes the experimental files selected for
the archived analyses, rather than complete filesystem copies
of the original boards.

### 03_Fault_Injection/Experimental_Evidence/

| Directory or file | Description |
|---|---|
| OrangePi/seriale_orange_log/ | Serial logs containing kernel panic evidence |
| Jetson_Orin/ | Persistent kernel logs containing kernel panic evidence |
| Jetson_Orin/KP_manifest.csv | Mapping between original and retained kernel panic logs |

Repeated copies of identical persistent kernel logs were reduced
during repository preparation.

The number of retained logs should not be interpreted directly
as the number of independent kernel panic events.

## 4. Fault Injection Analysis

### 04_Fault_Injection_Analysis/Common/

| Script | Description |
|---|---|
| metriche_originali_riuso.py | Shared response-quality scoring functions |

This script reuses the baseline evaluation pipeline and provides
common scoring functionality for the fault injection analyses.

### First_Campaign/Scripts/Comparative/

| Script | Description |
|---|---|
| 09_delta_fi.py | Calculates timing amplification for Orange Pi and Jetson Orin |
| 12_failure_mode_qualita.py | Combines timing and quality results to classify failure modes |
| 16_plot_delta_scala.py | Generates comparative timing amplification figures |

#### 09_delta_fi.py

Inputs:

- Archived experimental measurements.
- Control measurements.
- Injection event logs.
- Model-loading information where available.

Outputs:

- delta_per_ripetizione.csv
- delta_riepilogo.csv
- ripetizioni.csv

#### 12_failure_mode_qualita.py

Inputs:

- Orange Pi timing analysis results.
- Jetson Orin timing analysis results.
- Archived response-quality metrics.

Outputs:

- tabella_failure_mode.csv
- ripetizioni_classificate.csv
- intervalli_controllo.csv
- controllo_falsi_positivi.csv
- esempi_sdc.csv

#### 16_plot_delta_scala.py

Inputs:

- Orange Pi timing analysis results.
- Jetson Orin timing analysis results.

Outputs:

- Comparative timing amplification plots.
- valori_boxplot.csv

### First_Campaign/Scripts/OrangePi/

| Script | Description |
|---|---|
| 01_prepara_baseline_fi_q1.py | Prepares reference data and scoring inputs |
| calcola_controlli_0s_orange.py | Calculates quality metrics for control executions |
| calcola_metriche_mistral_orange_q1.py | Calculates Mistral fault injection quality metrics |
| calcola_metriche_65s.py | Evaluates available responses from 65-second delay experiments |
| verifica_65s_kp_primachiamata.py | Checks failure evidence for 65-second delay experiments |
| grafici_orange_result_fi_primachiamata.py | Generates Orange Pi quality and timing figures |

The plotting script uses archived metrics, experimental
measurements and kernel panic classification data.

### First_Campaign/Scripts/Jetson_Orin/

| Script | Description |
|---|---|
| orin_fi_grafici_NO_BASELINE.py | Processes fault injection data and generates quality and timing figures |
| prepara_orin_controllo_0s.py | Prepares control experiment data |
| analizza_output.py | Analyzes generated outputs |
| scan_lingua.py | Checks generated responses for language-related anomalies |
| analizza_q1_orin.py | Analyzes single-question experiments |
| analizza_load_q1_orin.py | Analyzes model-loading experiments |

The --plot option of orin_fi_grafici_NO_BASELINE.py generates
figures using previously calculated quality metrics.

Some diagnostic scripts retain paths from the original
Jetson Orin environment.

### First_Campaign/Results/

| Directory | Description |
|---|---|
| OrangePi/Delta/ | Orange Pi timing amplification results |
| OrangePi/Quality/ | Plotting data, metric coverage and failure classifications |
| OrangePi/Scoring/ | Detailed quality metrics and scoring inputs |
| Jetson_Orin/Delta/ | Jetson Orin timing amplification results |
| Jetson_Orin/Quality/ | Quality metrics, experimental inventory and failure evidence |
| Jetson_Orin/Scoring/ | Detailed fault injection and control quality metrics |
| Comparative/Delta/ | Data used for comparative timing figures |

Detailed metric CSV files are shared between the different
analysis workflows.

### First_Campaign/Figures/

| Directory | Contents |
|---|---|
| OrangePi/ | 100 quality and timing figures |
| Jetson_Orin/ | 100 quality and timing figures |
| Comparative/ | 10 comparative timing figures |

### Second_Campaign/Scripts/

| Script or file | Description |
|---|---|
| 17_campagna_punti_barre.py | Analyzes SDC occurrences at different injection offsets |
| 19_delta_seconda.py | Calculates second-campaign timing amplification |
| calcola_metriche_seconda_irq.py | Prepares scoring inputs and calculates response-quality metrics |
| genera_grafici_seconda_irq_TEMPI.py | Generates second-campaign quality and timing figures |
| gold_domande_fi_verificato.json | Reference answers for quality evaluation |
| LEGGIMI_GRAFICI_IRQ2.txt | Additional plotting instructions |
| LEGGIMI_SECONDA_FI_IRQ.txt | Additional second-campaign instructions |

#### 17_campagna_punti_barre.py

Inputs:

- Second-campaign experimental measurements.
- First-campaign reference and quality metrics.
- Second-campaign quality metrics.
- Experiment logs and interrupt counter snapshots.

Outputs:

- crash.csv
- riepilogo_punti.csv
- ripetizioni.csv
- sdc_casi.csv
- tempi_controllo.csv
- sdc_punti.png

#### 19_delta_seconda.py

Inputs:

- Second-campaign experimental measurements.
- First-campaign Orange Pi timing results.

Outputs:

- delta_per_ripetizione.csv
- valori_boxplot.csv
- Timing amplification figures.

#### calcola_metriche_seconda_irq.py

Prepares the experiment inventory and scoring inputs and
calculates response-quality metrics when the required
evaluation models are available.

#### genera_grafici_seconda_irq_TEMPI.py

Generates quality and timing figures from archived
second-campaign metrics.

### Second_Campaign/Results/

| Directory | Description |
|---|---|
| Delta/ | Timing amplification results |
| Metrics/ | Detailed quality metrics, scoring inputs and coverage tables |
| SDC/ | SDC analysis results and case classifications |

### Second_Campaign/Figures/

| Directory | Contents |
|---|---|
| Delta/ | 15 timing amplification figures |
| SDC/ | 1 SDC analysis figure |
| Quality_and_Timing/ | 212 quality and timing figures |

## 5. Root Files

| File | Description |
|---|---|
| README.md | Project overview, methodology and reproduction commands |
| FILES.md | Repository file guide |
| requirements.txt | Dependencies for offline analysis and plotting |
| requirements-scoring.txt | Additional dependencies for NLP scoring |
| .gitignore | Excludes generated outputs, model weights, caches and temporary files |
| .gitattributes | Defines line-ending handling and preserves experimental data files |

## 6. Generated Outputs

New outputs from the documented offline analysis commands
are saved under Generated_Results/.

This directory is excluded from Git and is not part of the
archived experimental results.

The analysis scripts use repository-relative paths where
possible. Hardware experiment scripts may require local
configuration before execution.

## 7. Original File Names

Several scripts, data files and supplementary instructions
retain their original Italian names.

These names are preserved to maintain compatibility between
scripts and experimental data and to avoid unnecessary changes
to the original experimental workflow.

Third-party code retains its original attribution and remains
subject to its respective license.
