#!/usr/bin/env python3

import argparse
import csv
import json
import os
import threading
import time
import urllib.request
from pathlib import Path



# System monitoring


def get_temp_c():
    path = Path("/sys/class/thermal/thermal_zone0/temp")

    try:
        return float(path.read_text().strip()) / 1000.0
    except Exception:
        return None


def read_rss_kb(pid):
    path = Path(f"/proc/{pid}/status")

    try:
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except Exception:
        pass

    return None


def read_cpu_ticks(pid):
    path = Path(f"/proc/{pid}/stat")

    try:
        content = path.read_text()

        end = content.rfind(")")

        if end == -1:
            return None

        fields = content[end + 2:].split()

        # utime + stime
        return int(fields[11]) + int(fields[12])

    except Exception:
        return None


def monitor_process(pid, stop_event, stats, interval_s=0.2):
    ticks_per_second = os.sysconf(
        os.sysconf_names["SC_CLK_TCK"]
    )

    cpu_count = os.cpu_count() or 1

    previous_ticks = read_cpu_ticks(pid)
    previous_time = time.monotonic()

    while not stop_event.wait(interval_s):

        now = time.monotonic()

        
        # RSS
        

        rss_kb = read_rss_kb(pid)

        if rss_kb is not None:
            stats["rss_peak_kb"] = max(
                stats["rss_peak_kb"],
                rss_kb
            )

        
        # CPU
        

        current_ticks = read_cpu_ticks(pid)

        if (
            previous_ticks is not None
            and current_ticks is not None
        ):
            elapsed = now - previous_time
            delta = current_ticks - previous_ticks

            if elapsed > 0 and delta >= 0:

                cpu = (
                    (delta / ticks_per_second)
                    / elapsed
                    * 100.0
                )

                stats["cpu_values"].append(
                    min(cpu, cpu_count * 100.0)
                )

        
        # Temperature
        

        temp = get_temp_c()

        if temp is not None:
            stats["temp_values"].append(temp)

        stats["sample_count"] += 1

        previous_ticks = current_ticks
        previous_time = now

    
    # Final sample
    

    rss_kb = read_rss_kb(pid)

    if rss_kb is not None:
        stats["rss_peak_kb"] = max(
            stats["rss_peak_kb"],
            rss_kb
        )

    temp = get_temp_c()

    if temp is not None:
        stats["temp_values"].append(temp)



# Server readiness


def wait_server_ready(server_url, timeout_s):

    url = server_url.rstrip("/") + "/v1/models"

    deadline = time.time() + timeout_s

    while time.time() < deadline:

        try:
            with urllib.request.urlopen(
                url,
                timeout=5
            ) as response:

                if 200 <= response.status < 500:
                    return True

        except Exception:
            pass

        time.sleep(1)

    return False



# Streaming inference


def stream_completion(
    server_url,
    model_name,
    prompt,
    max_tokens,
    temperature,
    timeout_s
):

    url = (
        server_url.rstrip("/")
        + "/v1/chat/completions"
    )

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer in English. The question may be ambiguous. "
                    "Give a concise and focused answer that explicitly addresses "
                    "the main plausible interpretations. "
                    "Use the provided context when available and prioritize "
                    "information supported by it. "
                    "If the context provides different answers for different "
                    "times, meanings, or interpretations, state each of them clearly. "
                    "Avoid unnecessary background information, long explanations, "
                    "and extensive bullet-point lists. "
                    "Keep the answer brief, but include all relevant distinctions "
                    "needed to resolve the ambiguity."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
        "stream": True,
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST",
    )

    
    # TIMING
    

    request_time = time.perf_counter()

    first_token_time = None
    end_time = None

    text_parts = []

    chunk_count = 0

    last_timings = {}

    
    # REQUEST
    

    with urllib.request.urlopen(
        request,
        timeout=timeout_s
    ) as response:

        for raw_line in response:

            now = time.perf_counter()

            line = raw_line.decode(
                "utf-8",
                errors="replace"
            ).strip()

            if not line.startswith("data:"):
                continue

            data = line[5:].strip()

            if data == "[DONE]":
                end_time = now
                break

            try:
                event = json.loads(data)

            except json.JSONDecodeError:
                continue

            
            # Backend timings
            

            if isinstance(
                event.get("timings"),
                dict
            ):
                last_timings = event["timings"]

            
            # Stream chunk
            

            piece = ""

            choices = event.get("choices")

            if (
                isinstance(choices, list)
                and choices
            ):

                choice = choices[0]

                delta = choice.get("delta")

                if (
                    isinstance(delta, dict)
                    and isinstance(
                        delta.get("content"),
                        str
                    )
                ):
                    piece = delta["content"]

                elif isinstance(
                    choice.get("text"),
                    str
                ):
                    piece = choice["text"]

            if piece:

                if first_token_time is None:
                    first_token_time = now

                text_parts.append(piece)

                chunk_count += 1

    
    # Request completion
    

    if end_time is None:
        end_time = time.perf_counter()

    generated_text = "".join(
        text_parts
    ).strip()

    if first_token_time is not None:

        ttft_s = (
            first_token_time
            - request_time
        )

    else:

        ttft_s = ""

    total_latency_s = (
        end_time
        - request_time
    )

    
    # TOKEN / TGS
    #
    # RKLLama può restituire timing backend non affidabili.
    # Conserviamo predicted_n quando disponibile.
    # Per TGS usiamo il valore backend solo se plausibile.
    

    generated_tokens = last_timings.get(
        "predicted_n",
        chunk_count
    )

    tgs = last_timings.get(
        "predicted_per_second",
        ""
    )

    try:
        tgs_numeric = float(tgs)

    except (TypeError, ValueError):
        tgs_numeric = 0.0

    if (
        tgs == ""
        or tgs_numeric <= 0
        or tgs_numeric > 100000
    ):

        if first_token_time is not None:

            generation_time = max(
                end_time - first_token_time,
                1e-9
            )

            tgs = (
                chunk_count
                / generation_time
            )

        else:

            tgs = ""

    return {
        "generated_text": generated_text,
        "ttft_s": ttft_s,
        "tgs_tokens_s": tgs,
        "total_latency_s": total_latency_s,
        "stream_chunk_count": chunk_count,
        "generated_tokens": generated_tokens,
    }



# ASQA


def ambiguity_group(n):

    if n == 2:
        return "low_2"

    if n in (3, 4):
        return "medium_3_4"

    return "high_5_6"


def load_asqa(path, limit=0):

    rows = []

    with Path(path).open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            rows.append(
                json.loads(line)
            )

            if (
                limit
                and len(rows) >= limit
            ):
                break

    return rows


def build_grounded_prompt(record):

    question = record[
        "ambiguous_question"
    ]

    context = str(
        record.get(
            "grounded_context",
            ""
        )
    ).strip()

    # Se il record non possiede grounded_context,
    # manteniamo il comportamento del benchmark Orin:
    # viene inviata solamente la domanda.
    if not context:
        return question

    return (
        "Context:\n"
        f"{context}\n\n"
        "Question:\n"
        f"{question}"
    )



# Utilities


def mean_or_blank(values):

    if values:
        return sum(values) / len(values)

    return ""


def safe_identifier(value):

    return str(value).replace(
        "-",
        "m"
    )



# Single inference


def run_record(
    args,
    record,
    prompt_index,
    execution_number,
    writer,
    csv_file,
    output_dir
):

    question = record[
        "ambiguous_question"
    ]

    grounded_context = str(
        record.get(
            "grounded_context",
            ""
        )
    ).strip()

    prompt = build_grounded_prompt(
        record
    )

    qa_pairs = record.get(
        "qa_pairs",
        []
    )

    annotations = record.get(
        "annotations",
        []
    )

    references = [
        annotation.get(
            "long_answer",
            ""
        )
        for annotation in annotations
        if annotation.get(
            "long_answer"
        )
    ]

    sample_id = str(
        record.get(
            "sample_id",
            prompt_index
        )
    )

    question_id = sample_id

    n_qa_pairs = len(
        qa_pairs
    )

    safe_id = safe_identifier(
        question_id
    )

    temp_label = str(
        args.temperature
    ).replace(
        ".",
        "_"
    )

    execution_id = (
        f"{safe_id}_exe_"
        f"{execution_number}_"
        f"temp_{temp_label}"
    )

    
    # Monitoring
    

    stats = {
        "rss_peak_kb": 0,
        "cpu_values": [],
        "temp_values": [],
        "sample_count": 0,
    }

    stop_event = threading.Event()

    monitor_thread = threading.Thread(
        target=monitor_process,
        args=(
            args.server_pid,
            stop_event,
            stats
        ),
        daemon=True,
    )

    monitor_thread.start()

    
    # Inference
    

    try:

        result = stream_completion(
            args.server_url,
            args.model_name,
            prompt,
            args.tokens,
            args.temperature,
            args.timeout,
        )

    finally:

        stop_event.set()

        monitor_thread.join(
            timeout=3
        )

    
    # Output files
    

    candidate_path = (
        output_dir
        / (
            f"candidate_"
            f"{prompt_index:04d}_"
            f"{execution_id}.txt"
        )
    )

    run_log_path = (
        output_dir
        / (
            f"run_"
            f"{prompt_index:04d}_"
            f"{execution_id}.json"
        )
    )

    candidate_path.write_text(
        (
            f"QUESTION_ID: {question_id}\n"
            f"PROMPT_INDEX: {prompt_index}\n"
            f"EXECUTION_NUMBER: {execution_number}\n"
            f"TEMPERATURE: {args.temperature}\n"
            f"NUM_QA_PAIRS: {n_qa_pairs}\n"

            "\n=== AMBIGUOUS QUESTION ===\n"
            f"{question}\n"

            "\n=== GROUNDED CONTEXT ===\n"
            f"{grounded_context if grounded_context else '[NO CONTEXT AVAILABLE]'}\n"

            "\n=== ACTUAL PROMPT ===\n"
            f"{prompt}\n"

            "\n=== GENERATED ANSWER ===\n"
            f"{result['generated_text']}\n"
        ),
        encoding="utf-8",
    )

    
    # CSV ROW
    

    row = {

        "execution_id":
            execution_id,

        "execution_number":
            execution_number,

        "question_id":
            question_id,

        "sample_id":
            sample_id,

        "prompt_index":
            prompt_index,

        "model":
            args.model_name,

        "mode":
            "warm",

        "temperature":
            args.temperature,

        "ambiguous_question":
            question,

        "grounded_context":
            grounded_context,

        "context_chars":
            len(grounded_context),

        "input_prompt":
            prompt,

        "num_qa_pairs":
            n_qa_pairs,

        "ambiguity_group":
            ambiguity_group(
                n_qa_pairs
            ),

        "qa_pairs_json":
            json.dumps(
                qa_pairs,
                ensure_ascii=False
            ),

        "references_json":
            json.dumps(
                references,
                ensure_ascii=False
            ),

        "candidate":
            result[
                "generated_text"
            ],

        "generated_tokens":
            result[
                "generated_tokens"
            ],

        "ttft_s":
            result[
                "ttft_s"
            ],

        "tgs_tokens_s":
            result[
                "tgs_tokens_s"
            ],

        "total_latency_s":
            result[
                "total_latency_s"
            ],

        "rss_peak_mb":
            (
                stats["rss_peak_kb"]
                / 1024.0
                if stats["rss_peak_kb"]
                else ""
            ),

        "cpu_avg_percent":
            mean_or_blank(
                stats["cpu_values"]
            ),

        "temp_avg_c":
            mean_or_blank(
                stats["temp_values"]
            ),

        "temp_peak_c":
            (
                max(
                    stats["temp_values"]
                )
                if stats["temp_values"]
                else ""
            ),

        "monitor_samples":
            stats[
                "sample_count"
            ],

        "stream_chunk_count":
            result[
                "stream_chunk_count"
            ],

        "candidate_path":
            str(
                candidate_path
            ),

        "run_log_path":
            str(
                run_log_path
            ),
    }

    
    # JSON RUN LOG
    

    run_log = {
        **row,
        "qa_pairs": qa_pairs,
        "references": references,
        "annotations": annotations,
    }

    run_log_path.write_text(
        json.dumps(
            run_log,
            ensure_ascii=False,
            indent=2
        )
        + "\n",
        encoding="utf-8",
    )

    
    # CSV
    

    writer.writerow(
        row
    )

    csv_file.flush()

    
    # Progress reporting
    

    print(
        f"[RUN {execution_number:02d}] "
        f"[Q {prompt_index:02d}] "
        f"id={question_id} | "
        f"qa_pairs={n_qa_pairs} | "
        f"TTFT={result['ttft_s']} | "
        f"TGS={result['tgs_tokens_s']} | "
        f"latency={result['total_latency_s']:.3f}s | "
        f"tokens={result['generated_tokens']}"
    )



# Main


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark warm ASQA "
            "su RKLLama/RK3588 NPU"
        )
    )

    parser.add_argument(
        "--model-name",
        default="qwen2.5-3b-instruct"
    )

    parser.add_argument(
        "--dataset",
        required=True
    )

    parser.add_argument(
        "--server-url",
        required=True
    )

    parser.add_argument(
        "--server-pid",
        type=int,
        required=True
    )

    parser.add_argument(
        "--temperature",
        type=float,
        required=True
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=30
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=768
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 = tutti i record"
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=900
    )

    parser.add_argument(
        "--server-ready-timeout",
        type=int,
        default=180
    )

    parser.add_argument(
        "--csv-path",
        required=True
    )

    parser.add_argument(
        "--output-dir",
        required=True
    )

    parser.add_argument(
        "--warmup-request",
        action="store_true"
    )

    args = parser.parse_args()

    
    # SERVER
    

    if not wait_server_ready(
        args.server_url,
        args.server_ready_timeout
    ):

        raise RuntimeError(
            f"Server non pronto: "
            f"{args.server_url}"
        )

    
    # DATASET
    

    records = load_asqa(
        args.dataset,
        args.limit
    )

    if not records:

        raise RuntimeError(
            "Il dataset ASQA non contiene record."
        )

    
    # Output directories
    

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = Path(
        args.csv_path
    )

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    
    # Unmeasured warm-up
    #
    # Usa lo stesso formato Context + Question
    # delle inferenze misurate.
    

    if args.warmup_request:

        print(
            "Warm-up non registrato..."
        )

        stream_completion(
            args.server_url,
            args.model_name,
            build_grounded_prompt(
                records[0]
            ),
            args.tokens,
            args.temperature,
            args.timeout,
        )

        print(
            "Warm-up completato."
        )

    
    # CSV fields
    

    fields = [
        "execution_id",
        "execution_number",
        "question_id",
        "sample_id",
        "prompt_index",
        "model",
        "mode",
        "temperature",
        "ambiguous_question",
        "grounded_context",
        "context_chars",
        "input_prompt",
        "num_qa_pairs",
        "ambiguity_group",
        "qa_pairs_json",
        "references_json",
        "candidate",
        "generated_tokens",
        "ttft_s",
        "tgs_tokens_s",
        "total_latency_s",
        "rss_peak_mb",
        "cpu_avg_percent",
        "temp_avg_c",
        "temp_peak_c",
        "monitor_samples",
        "stream_chunk_count",
        "candidate_path",
        "run_log_path",
    ]

    
    # Resume benchmark
    

    completed_ids = set()

    if (
        csv_path.exists()
        and csv_path.stat().st_size > 0
    ):

        with csv_path.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as existing_file:

            reader = csv.DictReader(
                existing_file
            )

            for row in reader:

                execution_id = row.get(
                    "execution_id"
                )

                if execution_id:
                    completed_ids.add(
                        execution_id
                    )

    write_header = (
        not csv_path.exists()
        or csv_path.stat().st_size == 0
    )

    
    # CSV
    

    with csv_path.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fields
        )

        if write_header:

            writer.writeheader()

            csv_file.flush()

        completed = len(
            completed_ids
        )

        total_runs = (
            len(records)
            * args.repetitions
        )

        if completed_ids:

            print(
                f"Ripresa attiva: "
                f"{completed}/{total_runs} "
                f"esecuzioni già presenti "
                f"nel CSV."
            )

        
        # Interleaved benchmark
        #
        # REPETITION 1:
        #     Q1 Q2 Q3 ... Q10
        #
        # REPETITION 2:
        #     Q1 Q2 Q3 ... Q10
        #
        # ...
        #
        # REPETITION 30:
        #     Q1 Q2 Q3 ... Q10
        #
        # Nessuno sleep viene inserito tra le domande.
        

        for execution_number in range(
            1,
            args.repetitions + 1
        ):

            print()

            print(
                "========================================"
            )

            print(
                f"REPETITION "
                f"{execution_number}/"
                f"{args.repetitions}"
            )

            print(
                "========================================"
            )

            for index, record in enumerate(
                records,
                start=1
            ):

                sample_id = str(
                    record.get(
                        "sample_id",
                        index
                    )
                )

                safe_id = safe_identifier(
                    sample_id
                )

                temp_label = str(
                    args.temperature
                ).replace(
                    ".",
                    "_"
                )

                execution_id = (
                    f"{safe_id}_exe_"
                    f"{execution_number}_"
                    f"temp_{temp_label}"
                )

                
                # Se già presente nel CSV, non viene ripetuta
                

                if execution_id in completed_ids:
                    continue

                
                # Execution
                

                run_record(
                    args,
                    record,
                    index,
                    execution_number,
                    writer,
                    csv_file,
                    output_dir,
                )

                completed_ids.add(
                    execution_id
                )

                completed += 1

                print(
                    f"Progresso temperatura "
                    f"{args.temperature}: "
                    f"{completed}/{total_runs}"
                )

    
    
    

    print()

    print(
        "========================================"
    )

    print(
        "BENCHMARK TEMPERATURA COMPLETATO"
    )

    print(
        "========================================"
    )

    print(
        f"CSV: {csv_path}"
    )

    print(
        f"Domande elaborate: "
        f"{len(records)}"
    )

    print(
        f"Ripetizioni per domanda: "
        f"{args.repetitions}"
    )

    print(
        f"Record attesi: "
        f"{len(records) * args.repetitions}"
    )


if __name__ == "__main__":
    main()