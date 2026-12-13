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
    ticks_per_second = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    cpu_count = os.cpu_count() or 1

    previous_ticks = read_cpu_ticks(pid)
    previous_time = time.monotonic()

    while not stop_event.wait(interval_s):
        now = time.monotonic()

        rss_kb = read_rss_kb(pid)
        if rss_kb is not None:
            stats["rss_peak_kb"] = max(
                stats["rss_peak_kb"],
                rss_kb
            )

        current_ticks = read_cpu_ticks(pid)

        if previous_ticks is not None and current_ticks is not None:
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

        temp = get_temp_c()
        if temp is not None:
            stats["temp_values"].append(temp)

        stats["sample_count"] += 1

        previous_ticks = current_ticks
        previous_time = now

    # Ultimo campione
    rss_kb = read_rss_kb(pid)
    if rss_kb is not None:
        stats["rss_peak_kb"] = max(
            stats["rss_peak_kb"],
            rss_kb
        )

    temp = get_temp_c()
    if temp is not None:
        stats["temp_values"].append(temp)



# SERVER


def wait_server_ready(server_url, timeout_s):
    url = server_url.rstrip("/") + "/v1/models"
    deadline = time.time() + timeout_s

    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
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
    url = server_url.rstrip("/") + "/v1/chat/completions"

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer the question based on the provided context. "
                    "Prioritize the information in the context over your own knowledge. "
                    "Give a concise answer without explanations or additional commentary."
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
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    request_time = time.perf_counter()
    first_token_time = None
    end_time = None

    text_parts = []
    chunk_count = 0
    last_timings = {}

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

            if isinstance(event.get("timings"), dict):
                last_timings = event["timings"]

            piece = ""
            choices = event.get("choices")

            if isinstance(choices, list) and choices:
                choice = choices[0]
                delta = choice.get("delta")

                if (
                    isinstance(delta, dict)
                    and isinstance(delta.get("content"), str)
                ):
                    piece = delta["content"]

                elif isinstance(choice.get("text"), str):
                    piece = choice["text"]

            if piece:
                if first_token_time is None:
                    first_token_time = now

                text_parts.append(piece)
                chunk_count += 1

    if end_time is None:
        end_time = time.perf_counter()

    generated_text = "".join(text_parts).strip()

    if first_token_time is not None:
        ttft_s = first_token_time - request_time
    else:
        ttft_s = ""

    total_latency_s = end_time - request_time

    # Se il backend fornisce timing affidabili li conserviamo,
    # altrimenti usiamo il conteggio dei chunk come fallback.
    generated_tokens = last_timings.get(
        "predicted_n",
        chunk_count
    )

    tgs = last_timings.get(
        "predicted_per_second",
        ""
    )

    # Alcune versioni/backend RKLLama possono restituire
    # timing non validi. In quel caso calcoliamo un fallback.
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

            tgs = chunk_count / generation_time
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



# DATASET


def load_squad2(path, limit=0):
    rows = []

    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            rows.append(json.loads(line))

            if limit and len(rows) >= limit:
                break

    return rows


def build_prompt(record):
    return (
        "Context:\n"
        f"{record['context']}\n\n"
        "Question:\n"
        f"{record['question']}"
    )



# Utilities


def mean_or_blank(values):
    return sum(values) / len(values) if values else ""


def safe_identifier(value):
    return str(value).replace("-", "m")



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
    question_id = str(record["id"])
    title = record.get("title", "")
    question = record["question"]
    context = record["context"]

    is_impossible = bool(
        record.get("is_impossible", False)
    )

    references = record.get("answers", [])
    answer_starts = record.get(
        "answer_starts",
        []
    )

    prompt = build_prompt(record)

    safe_id = safe_identifier(question_id)
    temp_label = str(
        args.temperature
    ).replace(".", "_")

    execution_id = (
        f"{safe_id}_exe_{execution_number}"
        f"_temp_{temp_label}"
    )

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
        monitor_thread.join(timeout=3)

    candidate_path = output_dir / (
        f"candidate_{prompt_index:04d}_"
        f"{execution_id}.txt"
    )

    run_log_path = output_dir / (
        f"run_{prompt_index:04d}_"
        f"{execution_id}.json"
    )

    candidate_path.write_text(
        (
            f"QUESTION_ID: {question_id}\n"
            f"PROMPT_INDEX: {prompt_index}\n"
            f"EXECUTION_NUMBER: {execution_number}\n"
            f"TEMPERATURE: {args.temperature}\n"
            f"IS_IMPOSSIBLE: {is_impossible}\n"
            "\n=== TITLE ===\n"
            f"{title}\n"
            "\n=== QUESTION ===\n"
            f"{question}\n"
            "\n=== CONTEXT ===\n"
            f"{context}\n"
            "\n=== REFERENCES ===\n"
            f"{references}\n"
            "\n=== ACTUAL PROMPT ===\n"
            f"{prompt}\n"
            "\n=== GENERATED ANSWER ===\n"
            f"{result['generated_text']}\n"
        ),
        encoding="utf-8",
    )

    row = {
        "execution_id": execution_id,
        "execution_number": execution_number,
        "question_id": question_id,
        "prompt_index": prompt_index,
        "model": args.model_name,
        "mode": "warm",
        "temperature": args.temperature,
        "title": title,
        "question": question,
        "context": context,
        "context_chars": len(context),
        "input_prompt": prompt,
        "is_impossible": is_impossible,
        "references_json": json.dumps(
            references,
            ensure_ascii=False
        ),
        "answer_starts_json": json.dumps(
            answer_starts,
            ensure_ascii=False
        ),
        "candidate": result["generated_text"],
        "generated_tokens": result["generated_tokens"],
        "ttft_s": result["ttft_s"],
        "tgs_tokens_s": result["tgs_tokens_s"],
        "total_latency_s": result["total_latency_s"],
        "rss_peak_mb": (
            stats["rss_peak_kb"] / 1024.0
            if stats["rss_peak_kb"]
            else ""
        ),
        "cpu_avg_percent": mean_or_blank(
            stats["cpu_values"]
        ),
        "temp_avg_c": mean_or_blank(
            stats["temp_values"]
        ),
        "temp_peak_c": (
            max(stats["temp_values"])
            if stats["temp_values"]
            else ""
        ),
        "monitor_samples": stats["sample_count"],
        "stream_chunk_count": result[
            "stream_chunk_count"
        ],
        "candidate_path": str(candidate_path),
        "run_log_path": str(run_log_path),
    }

    run_log = {
        **row,
        "references": references,
        "answer_starts": answer_starts,
    }

    run_log_path.write_text(
        json.dumps(
            run_log,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8",
    )

    writer.writerow(row)
    csv_file.flush()

    print(
        f"[RUN {execution_number:02d}] "
        f"[Q {prompt_index:02d}] "
        f"id={question_id} | "
        f"TTFT={result['ttft_s']} | "
        f"TGS={result['tgs_tokens_s']} | "
        f"latency={result['total_latency_s']:.3f}s | "
        f"tokens={result['generated_tokens']}"
    )



# Main


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark warm SQuAD2 "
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
        default=64
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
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

    
    # Server
    

    if not wait_server_ready(
        args.server_url,
        args.server_ready_timeout
    ):
        raise RuntimeError(
            f"Server non pronto: {args.server_url}"
        )

    
    # Dataset
    

    records = load_squad2(
        args.dataset,
        args.limit
    )

    if not records:
        raise RuntimeError(
            "Il dataset non contiene record."
        )

    
    # Directory
    

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = Path(args.csv_path)
    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    
    # Warm-up NON registrato
    

    if args.warmup_request:
        print("Warm-up non registrato...")

        stream_completion(
            args.server_url,
            args.model_name,
            build_prompt(records[0]),
            args.tokens,
            args.temperature,
            args.timeout,
        )

        print("Warm-up completato.")

    
    # CSV
    

    fields = [
        "execution_id",
        "execution_number",
        "question_id",
        "prompt_index",
        "model",
        "mode",
        "temperature",
        "title",
        "question",
        "context",
        "context_chars",
        "input_prompt",
        "is_impossible",
        "references_json",
        "answer_starts_json",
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

    
    # Interleaved benchmark
    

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

        completed = len(completed_ids)

        total_runs = (
            len(records)
            * args.repetitions
        )

        if completed_ids:
            print(
                f"Ripresa attiva: "
                f"{completed}/{total_runs} "
                f"esecuzioni già presenti nel CSV."
            )

        
        # ORDINE RICHIESTO:
        #
        # RUN 1: Q1 Q2 ... Q10
        # RUN 2: Q1 Q2 ... Q10
        # ...
        # RUN 30: Q1 Q2 ... Q10
        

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

                question_id = str(
                    record["id"]
                )

                safe_id = safe_identifier(
                    question_id
                )

                temp_label = str(
                    args.temperature
                ).replace(".", "_")

                execution_id = (
                    f"{safe_id}_exe_"
                    f"{execution_number}"
                    f"_temp_{temp_label}"
                )

                if execution_id in completed_ids:
                    continue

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
    print("========================================")
    print("BENCHMARK TEMPERATURA COMPLETATO")
    print("========================================")
    print(f"CSV: {csv_path}")
    print(f"Domande: {len(records)}")
    print(
        f"Ripetizioni: "
        f"{args.repetitions}"
    )
    print(
        f"Record attesi: "
        f"{len(records) * args.repetitions}"
    )


if __name__ == "__main__":
    main()