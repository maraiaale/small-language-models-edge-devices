from pathlib import Path
from types import SimpleNamespace
import csv, importlib.util, re
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / '04_Fault_Injection_Analysis' / 'First_Campaign' / 'Results' / 'OrangePi' / 'Scoring'
RAW = REPO / '03_Fault_Injection' / 'First_Campaign' / 'OrangePi' / 'Raw_Results'
BASE = ROOT.parent
OUT = REPO / 'Generated_Results' / 'First_Campaign' / 'OrangePi' / 'metriche_65s'
OUT.mkdir(parents=True, exist_ok=True)

QIDS = {
    'asqa': '7204208827008494698',
    'squad': '571ce9bddd7acb1400e4c1a2'
}

MODELS = {
    'qwen2.5-7b-instruct':
        'qwen2.5-7b-instruct/inj_orange',
    'mistral-7b-instruct-v0.3':
        'mistral-7b-instruct-v0.3/dati_mistral_2026-11-18/inj_orange'
}

TARGETS = (
    'drm_open',
    'rknpu_gem_mmap',
    'rknpu_gem_create_ioctl',
    'rknpu_gem_map_ioctl',
    'rknpu_gem_destroy_ioctl',
    'rknpu_gem_sync_ioctl',
    'rknpu_irq_core0',
    'rknpu_irq_core1',
    'rknpu_irq_core2',
    'rknpu_submit_ioctl'
)

ANS = (
    'candidate', 'generated_response', 'generated_text',
    'response_text', 'response', 'output_text',
    'answer_text', 'model_answer'
)

TIMES = (
    'ttft_s', 'tgs_tokens_s',
    'total_latency_s', 'generated_tokens'
)

baseline = next(
    (p for p in [
        ROOT / 'analisi_fault_q1/metriche/baseline_domande_fi_verificata.csv',
        ROOT / 'analisi_fault_q1/baseline_domande_fi.csv'
    ] if p.is_file()),
    None
)

if baseline is None:
    raise FileNotFoundError('Mancano i riferimenti baseline delle domande FI')

b = pd.read_csv(
    baseline, dtype=str, keep_default_na=False, encoding='utf-8-sig'
)

refs = {}

for ds, qid in QIDS.items():
    r = b[(b.dataset == ds) & (b.question_id == qid)]

    if r.empty:
        raise ValueError(f'Gold della domanda {ds}/{qid} non trovato')

    required = (
        ('references_json', 'qa_pairs_json')
        if ds == 'asqa' else ('references_json',)
    )

    for col in required:
        if col not in r.columns or r[col].nunique() != 1 or not r.iloc[0][col]:
            raise ValueError(f'Riferimenti {ds}/{col} non validi')

    refs[ds] = {
        'references_json': r.iloc[0]['references_json'],
        'qa_pairs_json': r.iloc[0].get('qa_pairs_json', '')
    }

def read_csv(p):
    with p.open('r', encoding='utf-8-sig', errors='replace', newline='') as f:
        first = f.readline()
        f.seek(0)
        sep = ';' if first.count(';') > first.count(',') else ','
        return list(csv.DictReader(f, delimiter=sep))

def pick(row, aliases):
    keys = {str(k).lower().strip(): k for k in row}
    return next(
        (str(row[keys[k]] or '').strip() for k in aliases if k in keys),
        ''
    )

def files_for(run):
    rd = run / 'results'
    top = sorted(rd.glob('*.csv'))

    if top:
        if any('_temp_' in p.name for p in top):
            return [
                p for p in top
                if 'temp_0.3' in p.name or 'temp_0_3' in p.name
            ]
        return top

    rep = sorted((rd / 'rep_csv').glob('*.csv'))
    return rep if rep else sorted(rd.rglob('*.csv'))

def panic_evidence(run):
    evid = []

    for p in (run / 'logs').rglob('*'):
        if not p.is_file():
            continue
        if not any(k in p.name.lower() for k in ('dmesg', 'event', 'kern')):
            continue

        lines = p.read_text(
            encoding='utf-8', errors='replace'
        ).splitlines()

        for n, line in enumerate(lines, 1):
            if re.search(r'kernel panic', line, re.I):
                evid.append(f'{p.name}:{n}:{line[:120]}')

    return ' | '.join(evid[:5])

fi = []
inventory = []

for model, rel in MODELS.items():
    for ds, subdir in [('asqa', 'asqa'), ('squad', 'squad2')]:
        folder = (
            RAW
            / rel / subdir / '65s'
        )

        for target in TARGETS:
            campaigns = sorted(
                [
                    p for p in folder.glob(target + '_*')
                    if p.is_dir()
                    and (p.name == target + '_q1' or '_stall' in p.name)
                ],
                key=lambda p: (
                    0 if p.name == target + '_q1' else 1,
                    p.name
                )
            )

            if not campaigns:
                inventory.append(dict(
                    model=model, dataset=ds, target=target,
                    ritardo_s=65, campagna='ASSENTE',
                    tipo='non_trovata', n_risposte=0,
                    kernel_panic='NON_VERIFICATO'
                ))

            for camp in campaigns:
                run_dirs = list(camp.glob('t0.3_*rep')) or [camp]

                for run in run_dirs:
                    sources = files_for(run)
                    count = 0

                    for source in sources:
                        for i, row in enumerate(read_csv(source), 1):
                            qid = pick(
                                row,
                                ('question_id', 'questionid', 'qid',
                                 'id', 'example_id')
                            )

                            if qid and qid != QIDS[ds]:
                                raise ValueError(
                                    f'ID domanda inatteso {qid} in {source}'
                                )

                            answer = pick(row, ANS)
                            if not answer:
                                continue

                            count += 1

                            num = pick(
                                row,
                                ('execution_number', 'rep',
                                 'rep_number', 'run_number')
                            )

                            if not num.isdigit():
                                m = re.search(
                                    r'rep[_-]?(\d+)', str(source), re.I
                                )
                                num = m.group(1) if m else str(count)

                            record = dict(
                                source_type='fi',
                                dataset=ds,
                                model=model,
                                question_id=QIDS[ds],
                                question_id_verificato=(
                                    'SI' if qid else 'NO_ID_NEL_FI'
                                ),
                                target=target,
                                delay_seconds=65,
                                campagna=camp.name,
                                tipo=(
                                    'q1' if camp.name == target + '_q1'
                                    else 'stall_esplorativa'
                                ),
                                execution_number=num,
                                execution_id=(
                                    f'fi65_{model}_{ds}_{target}_'
                                    f'{camp.name}_{count}'
                                ),
                                candidate=answer,
                                references_json=refs[ds]['references_json'],
                                qa_pairs_json=refs[ds]['qa_pairs_json'],
                                control='',
                                source_csv=str(source),
                                row_in_file=i
                            )

                            for met in TIMES:
                                record[met] = pick(row, (met,))

                            fi.append(record)

                    kp = panic_evidence(run)

                    inventory.append(dict(
                        model=model,
                        dataset=ds,
                        target=target,
                        ritardo_s=65,
                        campagna=str(run),
                        tipo=(
                            'q1' if camp.name == target + '_q1'
                            else 'stall_esplorativa'
                        ),
                        n_csv=len(sources),
                        n_risposte=count,
                        kernel_panic=(
                            'CONFERMATO' if kp else 'NON_CONFERMATO'
                        ),
                        evidenza_kp=kp,
                        nota='Mancanza di risposte non prova KP'
                    ))

pd.DataFrame(inventory).to_csv(
    OUT / 'inventario_65s.csv',
    index=False, encoding='utf-8-sig'
)

if not fi:
    print('Nessuna risposta 65s valutabile.')
    print('Creato soltanto inventario. Nessun valore inventato.')
    raise SystemExit(0)

f = pd.DataFrame(fi)

f.to_csv(
    OUT / 'input_metriche_65s.csv',
    index=False, encoding='utf-8-sig'
)

print('Risposte 65s da valutare:', len(f), flush=True)

original = Path(__file__).resolve().parents[3] / 'Common' / 'metriche_originali_riuso.py'

if not original.is_file():
    raise FileNotFoundError(f'Serve lo script originale {original}')

spec = importlib.util.spec_from_file_location(
    'metriche_originali', original
)

mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

args = SimpleNamespace(
    pipeline=Path(__file__).resolve().parents[4]/'02_Baseline'/'Analysis'/'calcola_metriche_baseline.py',
    qa_model=Path(__file__).resolve().parents[4]/'02_Baseline'/'Analysis'/'asqa_official'/'roberta-squad',
    bert_model='roberta-large',
    device='cpu',
    batch_size=8,
    skip_bert=False,
    skip_qa=False
)

scored, _ = mod.score_all(
    f,
    f.iloc[:0].copy(),
    args,
    OUT
)

scored.to_csv(
    OUT / 'metriche_fi_65s_dettaglio.csv',
    index=False, encoding='utf-8-sig'
)

print('METRICHE 65s:', OUT / 'metriche_fi_65s_dettaglio.csv')
print('INVENTARIO:', OUT / 'inventario_65s.csv')

