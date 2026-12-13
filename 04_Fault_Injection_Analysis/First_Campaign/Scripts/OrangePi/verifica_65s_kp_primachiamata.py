from pathlib import Path
import csv
import re
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / '04_Fault_Injection_Analysis' / 'First_Campaign' / 'Results' / 'OrangePi' / 'Scoring'
RAW = REPO / '03_Fault_Injection' / 'First_Campaign' / 'OrangePi' / 'Raw_Results'
BASE = RAW
OUT = REPO / "Generated_Results" / "First_Campaign" / "OrangePi" / "verifica_prove"
OUT.mkdir(parents=True, exist_ok=True)

FOLDERS = {
    "qwen2.5-7b-instruct":
        BASE / "qwen2.5-7b-instruct" / "inj_orange",

    "mistral-7b-instruct-v0.3":
        BASE / "mistral-7b-instruct-v0.3" /
        "dati_mistral_2026-11-18" / "inj_orange"
}

TARGETS = (
    "drm_open",
    "rknpu_gem_mmap",
    "rknpu_gem_create_ioctl",
    "rknpu_gem_map_ioctl",
    "rknpu_gem_destroy_ioctl",
    "rknpu_gem_sync_ioctl",
    "rknpu_irq_core0",
    "rknpu_irq_core1",
    "rknpu_irq_core2",
    "rknpu_submit_ioctl"
)

PANIC = re.compile(
    r"\bkernel panic\b|\bpanic\s*[-:]\s*not syncing\b",
    re.I
)

SUSPECT = re.compile(
    r"\b(?:soft lockup|hard lockup|watchdog|"
    r"job timeout|soft reset|hung task|call trace)\b",
    re.I
)

ANS = (
    "candidate", "generated_response", "generated_text",
    "response_text", "response", "output_text",
    "answer_text", "model_answer"
)

def check_csv(run):
    result = run / "results"
    files = sorted(result.rglob("*.csv")) if result.exists() else []
    n_answers = 0

    for file in files:
        try:
            with file.open(
                "r", encoding="utf-8-sig",
                errors="replace", newline=""
            ) as fh:

                first = fh.readline()
                fh.seek(0)

                sep = ";" if first.count(";") > first.count(",") else ","
                reader = csv.DictReader(fh, delimiter=sep)

                for row in reader:
                    aliases = {
                        str(k).lower().strip(): k
                        for k in row
                    }

                    answer = next(
                        (
                            str(row[aliases[k]] or "").strip()
                            for k in ANS if k in aliases
                        ),
                        ""
                    )

                    if answer and answer.lower() not in (
                        "nan", "none", "null"
                    ):
                        n_answers += 1

        except (OSError, csv.Error):
            continue

    return len(files), n_answers


def check_logs(run):
    folder = run / "logs"
    kp_hits = []
    suspect_hits = []
    armed = set()

    if not folder.is_dir():
        return kp_hits, suspect_hits, 0, 0

    files = [
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (
            ".log", ".txt", ".out", ".err", ".json"
        )
    ]

    for p in files:
        try:
            if p.stat().st_size > 30_000_000:
                continue

            with p.open(
                "r", encoding="utf-8", errors="replace"
            ) as fh:

                for line_num, line in enumerate(fh, 1):

                    if p.name == "eventi.log":
                        m = re.match(
                            r"FI_ARMED\s+\S+\s+\S+\s+(\d+)",
                            line
                        )
                        if m:
                            armed.add(int(m.group(1)))

                    if PANIC.search(line):
                        kp_hits.append(
                            f"{p.relative_to(run)}:"
                            f"{line_num}: {line.strip()[:180]}"
                        )

                    elif SUSPECT.search(line):
                        suspect_hits.append(
                            f"{p.relative_to(run)}:"
                            f"{line_num}: {line.strip()[:180]}"
                        )

        except OSError:
            continue

    return kp_hits, suspect_hits, len(files), len(armed)


records = []

for model, model_dir in FOLDERS.items():

    for dataset, ds_dir in (
        ("asqa", "asqa"),
        ("squad", "squad2")
    ):

        delay_dir = model_dir / ds_dir / "65s"

        if not delay_dir.is_dir():
            print("CARTELLA ASSENTE:", delay_dir)
            continue

        campaigns = sorted(
            p for p in delay_dir.iterdir() if p.is_dir()
        )

        for campaign in campaigns:

            target = next(
                (
                    t for t in sorted(
                        TARGETS, key=len, reverse=True
                    )
                    if campaign.name == t
                    or campaign.name.startswith(t + "_")
                ),
                None
            )

            if target is None:
                continue

            runs = list(
                campaign.glob("t0.3_*rep")
            ) or [campaign]

            for run in runs:

                match = re.fullmatch(
                    r"t0\.3_(\d+)rep", run.name
                )

                planned = (
                    int(match.group(1)) if match else None
                )

                n_csv, n_answers = check_csv(run)

                kp_hits, suspects, n_logs, n_armed = (
                    check_logs(run)
                )

                main = campaign.name == target + "_q1"

                single_attempt = (
                    planned == 1 or n_armed == 1
                )

                if kp_hits and single_attempt:
                    if n_answers == 0:
                        status = "KP_CONFERMATO"
                    else:
                        status = "KP_CON_RISPOSTA"

                elif kp_hits:
                    status = (
                        "KP_LOG_AGGREGATO_"
                        "REP_NON_ATTRIBUITA"
                    )

                elif n_answers == 0:
                    status = (
                        "CSV_VUOTO_KP_NON_CONFERMATO"
                    )

                elif planned and n_answers < planned:
                    status = (
                        "RISPOSTE_INCOMPLETE_"
                        "KP_NON_CONFERMATO"
                    )

                else:
                    status = "RISPOSTE_PRESENTI"

                records.append({
                    "model": model,
                    "dataset": dataset,
                    "target": target,
                    "delay_seconds": 65,
                    "campagna": campaign.name,
                    "tipo": "q1" if main else "altra_campagna",
                    "run_dir": str(run),
                    "rep_prevista": planned,
                    "n_csv": n_csv,
                    "n_risposte_nei_csv": n_answers,
                    "n_log_letti": n_logs,
                    "n_rep_fi_armed_nel_log": n_armed,
                    "n_righe_panic": len(kp_hits),
                    "esito": status,
                    "evidenza_kp": " | ".join(kp_hits[:5]),
                    "segnali_non_conclusivi":
                        " | ".join(suspects[:2])
                })

full = pd.DataFrame(records)

if full.empty:
    raise SystemExit(
        "Nessuna campagna 65s trovata."
    )

full.to_csv(
    OUT / "verifica_log_csv_65s.csv",
    index=False, encoding="utf-8-sig"
)

# Require kernel panic evidence in the log and
# one identifiable repetition without a response.
kp = full[
    full.esito == "KP_CONFERMATO"
].copy()

kp["n_kp_confermati"] = 1

kp.to_csv(
    OUT / "marker_KP_confermati_65s.csv",
    index=False, encoding="utf-8-sig"
)

uncertain = full[
    ~full.esito.isin([
        "RISPOSTE_PRESENTI",
        "KP_CONFERMATO"
    ])
].copy()

uncertain.to_csv(
    OUT / "prove_65s_non_chiarite.csv",
    index=False, encoding="utf-8-sig"
)

# Filter computed metrics.
metrics = (
    ROOT / "orange_result_fi_primachiamata"
    / "metriche_65s"
    / "metriche_fi_65s_dettaglio.csv"
)

if metrics.is_file():

    scored = pd.read_csv(metrics, low_memory=False)

    if "tipo" not in scored:
        scored["tipo"] = "DA_VERIFICARE"

    mask = scored["tipo"].eq("q1")

    required = (
        "candidate", "rougeL", "bertscore_f1",
        "ttft_s", "tgs_tokens_s",
        "total_latency_s"
    )

    for col in required:

        if col not in scored.columns:
            mask &= False

        elif col == "candidate":
            mask &= (
                scored[col].fillna("")
                .astype(str).str.strip().ne("")
            )

        else:
            mask &= pd.to_numeric(
                scored[col], errors="coerce"
            ).notna()

    problems = full[
        full.esito.str.startswith("KP_")
    ]

    bad_keys = set(
        zip(
            problems.model,
            problems.dataset,
            problems.target,
            problems.campagna
        )
    )

    mask &= ~scored.apply(
        lambda r: (
            str(r.get("model")),
            str(r.get("dataset")),
            str(r.get("target")),
            str(r.get("campagna"))
        ) in bad_keys,
        axis=1
    )

    scored.loc[mask].to_csv(
        OUT / "metriche_65s_candidati_ai_plot.csv",
        index=False, encoding="utf-8-sig"
    )

    scored.loc[~mask].to_csv(
        OUT / "metriche_65s_escluse_o_da_verificare.csv",
        index=False, encoding="utf-8-sig"
    )

    print("Risposte candidate per plot:", int(mask.sum()))
    print("Altre risposte separate:", int((~mask).sum()))

print()
print("Campagne analizzate:", len(full))
print("KP confermati:", len(kp))
print("Casi da verificare:", len(uncertain))
print("Output:", OUT)
