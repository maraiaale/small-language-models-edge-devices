"""Orange Pi first-campaign quality and timing boxplots.

Plot baseline and FI results at 0.5, 3 and 25 s.
Use serial-confirmed kernel panics at 65 s from
classificazione_40_target_65s.csv.

Exclude incomplete 65 s campaigns from numeric distributions.
Use precomputed NLP metrics.
"""
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import LogLocator, ScalarFormatter, NullFormatter
from matplotlib.transforms import blended_transform_factory
from matplotlib.colors import to_rgb, to_hex

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / '04_Fault_Injection_Analysis' / 'First_Campaign' / 'Results' / 'OrangePi' / 'Scoring'
RAW = REPO / '03_Fault_Injection' / 'First_Campaign' / 'OrangePi' / 'Raw_Results'
OUT = REPO / 'Generated_Results' / 'First_Campaign' / 'OrangePi' / 'Figures'
FIGURES = OUT / 'GRAFICI_PER_DATASET_V4'
FIROOT = RAW
BASE = REPO / '02_Baseline' / 'Analysis' / 'risultati_completi' / 'orange'
SERIAL_CANDIDATES = [
    ROOT / 'classificazione_40_target_65s.csv',
    ROOT / 'orange_result_fi_primachiamata' / 'classificazione_40_target_65s.csv',
    ROOT / 'analisi_seriale_orange' / 'classificazione_40_target_65s.csv',
]
MODELS = {
    'Qwen 2.5 7B': FIROOT / 'qwen2.5-7b-instruct' / 'inj_orange',
    'Mistral 7B': FIROOT / 'mistral-7b-instruct-v0.3' / 'dati_mistral_2026-11-18' / 'inj_orange',
}
QIDS = {'asqa': '7204208827008494698', 'squad': '571ce9bddd7acb1400e4c1a2'}
PHASES = {
    'caricamento': ['drm_open', 'rknpu_gem_mmap', 'rknpu_gem_create_ioctl', 'rknpu_gem_map_ioctl'],
    'prefill': ['rknpu_irq_core0', 'rknpu_irq_core1', 'rknpu_irq_core2', 'rknpu_submit_ioctl', 'rknpu_gem_sync_ioctl'],
    'smontaggio': ['rknpu_gem_destroy_ioctl'],
}
TARGETS = sum(PHASES.values(), [])
# Plot colors and model styles.
COLORS = ['#174A97', '#00A6B2', '#C62835', '#27973B', '#7948B5',
          '#F28A15', '#D52D91', '#B39416', '#465467', '#905024']
COLOR = dict(zip(TARGETS, COLORS))
LABELS = {
    'drm_open': 'DRM open', 'rknpu_gem_mmap': 'GEM mmap',
    'rknpu_gem_create_ioctl': 'GEM create', 'rknpu_gem_map_ioctl': 'GEM map',
    'rknpu_irq_core0': 'IRQ core 0', 'rknpu_irq_core1': 'IRQ core 1',
    'rknpu_irq_core2': 'IRQ core 2', 'rknpu_submit_ioctl': 'Submit',
    'rknpu_gem_sync_ioctl': 'GEM sync', 'rknpu_gem_destroy_ioctl': 'GEM destroy',
}
METRICS = {
    'rouge1': 'ROUGE-1', 'rouge2': 'ROUGE-2', 'rougeL': 'ROUGE-L',
    'rougeLsum': 'ROUGE-Lsum',
    'bertscore_precision': 'BERTScore Precision',
    'bertscore_recall': 'BERTScore Recall',
    'bertscore_f1': 'BERTScore F1',
    'ttft_s': 'TTFT [s]',
    'total_latency_s': 'Total latency [s]',
    'tgs_tokens_s': 'TGS [tokens/s]',
    'generated_tokens': 'Generated tokens',
    'disambig_f1': 'Disambig-F1', 'disambig_em': 'Disambig-EM',
    'exact_match': 'Exact Match', 'token_f1': 'Token-F1',
}
COMMON = ['rouge1', 'rouge2', 'rougeL', 'bertscore_precision',
          'bertscore_recall', 'bertscore_f1', 'ttft_s',
          'total_latency_s', 'tgs_tokens_s', 'generated_tokens']
SPECIFIC = {'asqa': ['rougeLsum', 'disambig_f1', 'disambig_em'],
            'squad': ['exact_match', 'token_f1']}
DELAYS = [('Baseline', 0), ('0,5 s', 0.5), ('3 s', 3), ('25 s', 25), ('65 s', 65)]
ALIASES = {
    'ttft_s': ['ttft_s', 'ttft', 'time_to_first_token_s'],
    'total_latency_s': ['total_latency_s', 'total_latency', 'latency_s', 'total_time_s'],
    'tgs_tokens_s': ['tgs_tokens_s', 'tgs', 'tokens_per_second', 'tgs_token_s'],
    'generated_tokens': ['generated_tokens', 'num_generated_tokens', 'tokens_generated'],
}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.labelsize': 15,
    'axes.linewidth': 1.05, 'hatch.linewidth': 1.15,
    'xtick.labelsize': 13, 'ytick.labelsize': 11.5,
})


def ds_match(value):
    value = str(value).lower().strip()
    if value == 'asqa':
        return 'asqa'
    if value in ('squad', 'squad2', 'squad 2.0'):
        return 'squad'
    return None


def model_match(value):
    value = str(value).lower()
    if 'qwen' in value and '7b' in value:
        return 'Qwen 2.5 7B'
    if 'mistral' in value and '7b' in value:
        return 'Mistral 7B'
    return None


def read_csv(path):
    try:
        return pd.read_csv(path, low_memory=False, dtype={'question_id': str, 'fi_question_id': str})
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
        warnings.warn(f'CSV non leggibile: {path} ({exc})')
        return pd.DataFrame()


def numeric(row, names):
    for col in names:
        if col in row.index:
            v = pd.to_numeric(pd.Series([row[col]]), errors='coerce').iloc[0]
            if pd.notna(v) and np.isfinite(v):
                return float(v)
    return np.nan


def canonical(frame, ds, model, target, delay, origin):
    """Keep one row per measured response without imputation or pseudo-replication."""
    records = []
    if frame.empty:
        return records
    for j, (_, row) in enumerate(frame.iterrows(), 1):
        qid = str(row.get('question_id', row.get('fi_question_id', ''))).strip()
        if qid.endswith('.0'):
            qid = qid[:-2]
        if qid and qid.lower() not in ('nan', 'none') and qid != QIDS[ds]:
            continue
        candidate = str(row.get('candidate', row.get('response', ''))).strip()
        if 'candidate' in frame.columns and candidate.lower() in ('', 'nan', 'none', 'null'):
            continue
        try:
            rep = int(float(row.get('execution_number', row.get('rep', row.get('ripetizione', j)))))
        except (ValueError, TypeError, OverflowError):
            rep = j
        if rep < 1 or rep > 10:
            continue
        rec = dict(dataset=ds, model=model, target=target, delay=delay,
                   rep=rep, source=origin, validazione='CSV', candidate_presente=bool(candidate))
        for metric in METRICS:
            rec[metric] = numeric(row, ALIASES.get(metric, [metric]))
        records.append(rec)
    return records


def load_serial_kp():
    p = next((p for p in SERIAL_CANDIDATES if p.is_file()), None)
    if p is None:
        raise FileNotFoundError('Manca classificazione_40_target_65s.csv. '
                                'Mettila accanto allo script prima dei plot.')
    raw = read_csv(p)
    required = {'modello', 'dataset', 'target', 'ritardo_s', 'esito', 'messaggio_KP'}
    if not required.issubset(raw.columns):
        raise ValueError(f'Colonne mancanti in {p}: {sorted(required-set(raw.columns))}')
    rows = []
    for _, r in raw.iterrows():
        model = model_match(r['modello'])
        ds = ds_match(r['dataset'])
        target = str(r['target']).strip()
        delay = pd.to_numeric(r['ritardo_s'], errors='coerce')
        panic_line = str(r['messaggio_KP'])
        if not (model in MODELS and ds in QIDS and target in TARGETS and delay == 65):
            continue
        if str(r['esito']).strip().upper() != 'KP' or not re.search(r'kernel\s+panic', panic_line, re.I):
            continue
        rows.append({
            'model': model, 'dataset': ds, 'target': target, 'delay': 65,
            'esito': 'KP', 'evidenza_seriale': panic_line,
            'cattura_seriale': r.get('cattura_seriale', ''),
            'tag_campagna': r.get('tag_campagna_identificato', ''),
            'associazione': r.get('associazione', ''),
        })
    kp = pd.DataFrame(rows)
    if kp.empty:
        raise ValueError('Nessun Kernel panic esplicito nella classificazione seriale.')
    keys = ['dataset', 'model', 'target', 'delay']
    if kp.duplicated(keys).any():
        raise ValueError('La classificazione seriale contiene duplicati per modello/dataset/target.')
    if len(kp) != 40:
        warnings.warn(f'KP seriali validi: {len(kp)}/40 (gli altri NON vengono inventati)')
    kp.to_csv(OUT / 'KP_65S_DA_SERIALE.csv', index=False, encoding='utf-8-sig')
    return kp


def find_audit():
    candidates = [
        ROOT / 'AUDIT_FI_LOG_VALIDATI' / 'audit_640_ripetizioni.csv',
        ROOT / 'analisi_fault_q1' / 'delta_validati' / 'audit_640_ripetizioni.csv',
        ROOT / 'audit_640_ripetizioni.csv',
    ]
    p = next((p for p in candidates if p.is_file()), None)
    if not p:
        hits = list(ROOT.glob('**/audit_640_ripetizioni.csv'))
        p = hits[0] if hits else None
    if not p:
        return {}, False
    a = read_csv(p)
    required = {'dataset', 'ritardo', 'target', 'ripetizione', 'rep_status', 'n_injection_logs'}
    if not required.issubset(a.columns):
        warnings.warn(f'Audit senza colonne richieste: {p}')
        return {}, False
    lookup = {}
    for _, r in a.iterrows():
        ds = ds_match(r['dataset'])
        if ds not in QIDS or str(r['target']) not in TARGETS:
            continue
        try:
            delay = float(str(r['ritardo']).lower().rstrip('s'))
            rep = int(r['ripetizione'])
            ninj = int(r['n_injection_logs'])
        except (ValueError, TypeError, OverflowError):
            continue
        lookup[ds, str(r['target']), delay, rep] = (
            str(r['rep_status']).strip().lower() == 'ok' and ninj == 1,
            ninj, str(r['rep_status'])
        )
    print(f'AUDIT Qwen letto: {p} | righe rilevanti: {len(lookup)}', flush=True)
    return lookup, True


def find_baseline(ds, model):
    candidates = []
    ds_roots = [BASE / ds]
    if ds == 'squad':
        ds_roots.append(BASE / 'squad2')
    for root in ds_roots:
        if root.exists():
            candidates.extend(root.rglob('metriche_dettaglio.csv'))
            candidates.extend(root.rglob('metriche_complete.csv'))
    # Fallback to scored Qwen baseline repetitions.
    if model == 'Mistral 7B':
        candidates.append(ROOT / 'orange_result_fi_primachiamata' / 'SCORING_MISTRAL' / 'metriche_controlli_dettaglio.csv')
    if model == 'Qwen 2.5 7B':
        candidates.extend([
            ROOT / 'analisi_fault_q1' / 'metriche' / 'baseline_domande_fi_verificata.csv',
            ROOT / 'fi_analysis' / 'baseline_domande_fi_verificata.csv',
        ])
    items = []
    for p in dict.fromkeys(candidates):
        if not p.is_file():
            continue
        d = read_csv(p)
        if d.empty:
            continue
        if 'dataset' in d.columns:
            d = d[d['dataset'].map(ds_match) == ds]
        if 'model' in d.columns:
            d = d[d['model'].map(model_match) == model]
        elif model_match(p) != model:
            continue
        if 'temperature' in d.columns:
            d = d[np.isclose(pd.to_numeric(d['temperature'], errors='coerce'), 0.3)]
        if 'mode' in d.columns:
            mode = d['mode'].fillna('').astype(str).str.lower()
            d = d[(mode == 'warm') | (mode == '')]
        if not d.empty:
            items.extend(canonical(d, ds, model, 'baseline', 0, str(p)))
    if not items:
        return []
    # Use the first ten repetitions per model without target duplication.
    return (pd.DataFrame(items).sort_values(['rep', 'source'])
            .drop_duplicates('rep').head(10).to_dict('records'))


def campaign_folder(root, ds, delay, target):
    # Use only _q1 runs at 0.5, 3 and 25 s.
    parent = root / ('asqa' if ds == 'asqa' else 'squad2') / f'{delay:g}s'
    folder = parent / (target + '_q1')
    if not folder.is_dir():
        return None
    subdirs = sorted(folder.glob('t0.3_*rep'), key=lambda p: p.name)
    return subdirs[0] if subdirs else None


def load_raw(folder):
    if folder is None:
        return pd.DataFrame()
    results = folder / 'results'
    if not results.is_dir():
        return pd.DataFrame()
    top = sorted(results.glob('*.csv'))
    with_temp = [p for p in top if '0.3' in p.name or '0_3' in p.name]
    if with_temp:
        top = with_temp
    if top:
        frames = [read_csv(p) for p in top]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    frames = []
    for p in sorted((results / 'rep_csv').glob('*.csv')):
        frame = read_csv(p)
        if frame.empty:
            continue
        m = re.search(r'rep[_-]?(\d+)', p.stem, re.I)
        if m and 'execution_number' not in frame.columns:
            frame['execution_number'] = int(m.group(1))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_qwen_scored():
    paths = [ROOT / 'analisi_fault_q1' / 'metriche' / 'metriche_fi_dettaglio.csv',
             ROOT / 'fi_analysis' / 'metriche_fi_dettaglio.csv']
    p = next((x for x in paths if x.is_file()), None)
    data = {}
    if not p:
        return data
    frame = read_csv(p)
    for (ds_raw, target, delay_raw), group in frame.groupby(['dataset', 'target', 'delay_seconds']):
        ds = ds_match(ds_raw)
        try:
            delay = float(delay_raw)
        except (ValueError, TypeError):
            continue
        if ds in QIDS and target in TARGETS and delay in (0.5, 3, 25):
            data[ds, target, delay] = canonical(group, ds, 'Qwen 2.5 7B', target, delay, str(p))
    print(f'Metriche FI storiche Qwen: {p}', flush=True)
    return data


def load_mistral_scored():
    # Optional scored Mistral FI results at 0.5, 3 and 25 s.
    # Use the baseline NLP scoring pipeline.
    candidates = [
        ROOT / 'orange_result_fi_primachiamata' / 'SCORING_MISTRAL' / 'metriche_fi_dettaglio.csv',
        ROOT / 'analisi_fault_q1' / 'metriche' / 'metriche_fi_mistral_dettaglio.csv',
        ROOT / 'orange_result_fi_primachiamata' / 'SCORING_MISTRAL' / 'metriche_fi_dettaglio.csv',
    ]
    result = {}
    for path in candidates:
        if not path.is_file():
            continue
        frame = read_csv(path)
        needed = {'dataset', 'target', 'delay_seconds'}
        if not needed.issubset(frame.columns):
            continue
        if 'model' in frame.columns:
            frame = frame[frame['model'].map(model_match) == 'Mistral 7B']
        for (ds_raw, target, delay_raw), group in frame.groupby(['dataset','target','delay_seconds']):
            ds = ds_match(ds_raw)
            try:
                delay = float(delay_raw)
            except (ValueError, TypeError):
                continue
            if ds in QIDS and target in TARGETS and delay in (0.5, 3, 25):
                result[ds, target, delay] = canonical(group, ds, 'Mistral 7B', target, delay, str(path))
        print(f'Metriche NLP Mistral caricate: {path}', flush=True)
        break
    return result


def sources(kp):
    records = []
    inventory = []
    rejects = []
    audit, audit_found = find_audit()
    scored_qwen = load_qwen_scored()
    scored_mistral = load_mistral_scored()
    serial = {(r['dataset'], r['model'], r['target']): r for _, r in kp.iterrows()}
    for ds in QIDS:
        for model, root in MODELS.items():
            baseline = find_baseline(ds, model)
            records.extend(baseline)
            inventory.append(dict(dataset=ds, model=model, target='baseline', delay=0,
                                  n_expected=10, n_numeric=len(baseline), n_excluded=0,
                                  status='BASELINE' if len(baseline) == 10 else 'BASELINE_INCOMPLETA',
                                  campaign='baseline', audit='non_applicabile'))
            for delay in (0.5, 3, 25, 65):
                for target in TARGETS:
                    if delay == 65:
                        marker = serial.get((ds, model, target))
                        inventory.append(dict(
                            dataset=ds, model=model, target=target, delay=65,
                            n_expected=10, n_numeric=0, n_excluded=0,
                            status='KP' if marker is not None else 'NC_NON_VERIFICATO',
                            campaign=str(marker.get('tag_campagna', '')) if marker is not None else '',
                            audit='cattura_seriale' if marker is not None else 'assente',
                            note='1 tentativo, 9 non eseguiti; nessun punteggio numerico',
                        ))
                        continue
                    folder = campaign_folder(root, ds, delay, target)
                    raw = canonical(load_raw(folder), ds, model, target, delay, str(folder or ''))
                    saved = (scored_qwen if model == 'Qwen 2.5 7B' else scored_mistral).get((ds, target, delay), [])
                    # Prefer computed NLP scores over missing raw values.
                    merged = {r['rep']: r.copy() for r in raw}
                    for r in saved:
                        if r['rep'] not in merged:
                            merged[r['rep']] = r.copy()
                        else:
                            for metric in METRICS:
                                if pd.notna(r.get(metric)):
                                    merged[r['rep']][metric] = r[metric]
                    good = []
                    discarded = 0
                    no_audit = 0
                    for rep, row in sorted(merged.items()):
                        if model == 'Qwen 2.5 7B' and audit_found:
                            detail = audit.get((ds, target, delay, rep))
                            if detail is not None and not detail[0]:
                                rejects.append(dict(dataset=ds, model=model, target=target,
                                                    delay=delay, rep=rep, reason='INIEZIONI_NON_UNA',
                                                    n_injections=detail[1], source=row['source']))
                                discarded += 1
                                continue
                            if detail is None:
                                no_audit += 1
                                row['validazione'] = 'AUDIT_NON_TROVATO'
                            else:
                                row['validazione'] = 'AUDIT_INIEZIONE_OK'
                        else:
                            row['validazione'] = 'DA_VERIFICARE_LOG' if model == 'Mistral 7B' else 'AUDIT_ASSENTE'
                        good.append(row)
                    records.extend(good)
                    status = 'OK' if len(good) == 10 else ('INCOMPLETA' if good else 'SENZA_DATI')
                    inventory.append(dict(dataset=ds, model=model, target=target, delay=delay,
                                          n_expected=10, n_numeric=len(good), n_excluded=discarded,
                                          status=status, campaign=str(folder or ''),
                                          audit=('parziale' if no_audit else 'verificato') if model == 'Qwen 2.5 7B' and audit_found
                                          else 'da_verificare' if model == 'Mistral 7B' else 'non_disponibile'))
    data = pd.DataFrame(records)
    inv = pd.DataFrame(inventory)
    pd.DataFrame(rejects, columns=['dataset','model','target','delay','rep','reason','n_injections','source']).to_csv(
        OUT / 'PROVE_SCARTATE.csv', index=False, encoding='utf-8-sig')
    return data, inv


def tint(hexcolor):
    rgb = np.array(to_rgb(hexcolor))
    return to_hex(rgb * 0.68 + np.ones(3) * 0.32)


def draw_panel(ax, df, inv, kp_set, ds, metric, targets):
    n = len(targets)
    step = 0.54
    span = 2 * n * step
    gap = max(1.3, step * 2.5)
    block = span + gap
    centers = []
    all_values = []
    markers = []
    ds_rows = df[df['dataset'] == ds] if not df.empty else pd.DataFrame()
    for g, (label, delay) in enumerate(DELAYS):
        start = g * block
        centers.append(start + (span - step) / 2)
        if delay == 0:
            # Display one baseline box per model.
            for mi, model in enumerate(MODELS):
                pos = start + span / 2 + (mi - 0.5) * step * 1.6
                subset = ds_rows[(ds_rows['model'] == model) & (ds_rows['delay'] == 0)]
                draw_values(ax, subset, metric, pos, '#526477', model, step * 1.2, all_values)
        else:
            for ti, target in enumerate(targets):
                for mi, model in enumerate(MODELS):
                    pos = start + (2*ti + mi) * step
                    if delay == 65:
                        if (ds, model, target) in kp_set:
                            stamp = 'KP'
                            markers.append((pos, model, target, stamp))
                        else:
                            markers.append((pos, model, target, 'NC'))
                        continue
                    subset = ds_rows[(ds_rows['model'] == model) &
                                     (ds_rows['delay'] == delay) &
                                     (ds_rows['target'] == target)]
                    draw_values(ax, subset, metric, pos, COLOR[target], model, step * 0.82, all_values)
        if g < len(DELAYS)-1:
            ax.axvline(start+span+gap/2-step/2, color='#B4BDCA', lw=1.05, ls=(0, (5, 5)))
    ax.set_xlim(-step*2, 4*block+span+step)
    ax.set_xticks(centers, [name for name, _ in DELAYS])
    ax.tick_params(axis='x', length=0, pad=12)
    ax.tick_params(axis='y', pad=6)
    ax.grid(axis='y', alpha=0.19, color='#738198', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#8D9BAA')
    ax.spines['bottom'].set_color('#8D9BAA')
    ax.set_ylabel(METRICS[metric], weight='bold', labelpad=8)
    if all_values:
        v = np.array(all_values, dtype=float)
        v = v[np.isfinite(v)]
        lo, hi = float(np.min(v)), float(np.max(v))
        span_y = max(hi-lo, abs(hi)*0.05, 0.03)
        if metric in ('ttft_s', 'total_latency_s') and lo > 0 and hi / lo >= 4:
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.,2.,3.,5.), numticks=12))
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(max(lo * .85, 1e-5), hi * 1.16)
        else:
            bottom = lo-span_y*.16
            top = hi+span_y*.25
            if metric in ('rouge1','rouge2','rougeL','rougeLsum','bertscore_f1',
                          'bertscore_precision','bertscore_recall','token_f1','exact_match',
                          'disambig_f1','disambig_em'):
                bottom = max(0, bottom)
                top = min(1.02, max(top, bottom+.02))
            ax.set_ylim(bottom, top)
    else:
        ax.set_ylim(0, 1)
        if metric in SPECIFIC['squad'] and ds == 'asqa' or metric in SPECIFIC['asqa'] and ds == 'squad':
            label = 'Metrica non applicabile'
        else:
            label = 'Nessun dato numerico disponibile'
        ax.text(.5, .48, label, transform=ax.transAxes,
                ha='center', va='center', color='#667487', fontsize=14)
    # Reserve space for kernel panic markers.
    if all_values:
        _z = np.asarray(all_values, dtype=float)
        _z = _z[np.isfinite(_z)]
        if _z.size:
            _a, _b = float(_z.min()), float(_z.max())
            if ax.get_yscale() == 'log' and _a > 0:
                _r = max(np.log(_b / _a), .05)
                ax.set_ylim(_a * np.exp(-.06 * _r), _b * np.exp(.22 * _r))
            else:
                _r = max(_b - _a, abs(_b) * .008, .012 if metric in ('rouge1','rouge2','rougeL','rougeLsum','bertscore_f1','bertscore_precision','bertscore_recall','disambig_f1','disambig_em','exact_match','token_f1') else .05)
                _bottom = _a - .06 * _r
                if metric in ('rouge1','rouge2','rougeL','rougeLsum','bertscore_f1','bertscore_precision','bertscore_recall','disambig_f1','disambig_em','exact_match','token_f1') and _a >= 0:
                    _bottom = max(0, _bottom)
                ax.set_ylim(_bottom, _b + .22 * _r)
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    
    # One marker if both models have serial-confirmed panics.
    # Center the marker between models.
    for target in targets:
        hits = [(float(pos), model) for pos, model, t, label in markers
                if t == target and str(label).startswith('KP')]
        if not hits:
            continue
        edge = COLOR[target]
        if len(hits) == 2:
            positions = [sum(x for x, _ in hits)/2.0]
        else:
            # Mark confirmed kernel panics only.
            positions = [x for x, _ in hits]
        for x in positions:
            width = step * (1.76 if len(hits) == 2 else 0.87)
            ax.add_patch(Rectangle(
                (x-width/2, .935), width, .045,
                facecolor='none', edgecolor=edge, linewidth=1.5,
                linestyle=(0,(4,2)), transform=trans, clip_on=False, zorder=8))
            ax.text(x, .9575, 'KP', ha='center', va='center',
                    color=edge, fontsize=9.1, weight='bold',
                    transform=trans, clip_on=False, zorder=10)


def draw_values(ax, subset, metric, pos, color, model, width, all_values):
    if subset.empty or metric not in subset.columns:
        return
    values = pd.to_numeric(subset[metric], errors='coerce').to_numpy(float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return
    # Exclude outliers from axis scaling, not from statistics.
    _q1,_q3=np.quantile(values,[.25,.75])
    _iqr=_q3-_q1
    _visible=values[(values>=_q1-1.5*_iqr)&(values<=_q3+1.5*_iqr)]
    all_values.extend((_visible if _visible.size else values).tolist())
    if len(values) == 1:
        ax.scatter([pos], values, s=34, marker='o' if model=='Qwen 2.5 7B' else 'D',
                   color=color, edgecolors='#FFFFFF', linewidths=.5, zorder=7)
        return
    bp = ax.boxplot([values], positions=[pos], widths=width, manage_ticks=False,
                    patch_artist=True, whis=1.5, showfliers=False,
                    boxprops=dict(facecolor=tint(color), edgecolor=color, linewidth=1.7),
                    whiskerprops=dict(color=color, linewidth=1.25),
                    capprops=dict(color=color, linewidth=1.25),
                    medianprops=dict(color='#111820', linewidth=2.0),
                    flierprops=dict(marker='o', markersize=3.8,
                                    markerfacecolor=color, markeredgecolor='#FFFFFF', markeredgewidth=.45))
    bp['boxes'][0].set_hatch('///' if model=='Mistral 7B' else '')


def make_figure(df, inv, kp, metric, scope, targets, ds):
    is_full = scope == 'completo'
    width = 19 if is_full else (17 if len(targets) >= 4 else 15)
    fig, ax = plt.subplots(figsize=(width, 9.2), dpi=140)
    fig.subplots_adjust(left=.072, right=.984, bottom=.105, top=.665)
    kp_set = {(r['dataset'], r['model'], r['target']) for _, r in kp.iterrows()}
    draw_panel(ax, df, inv, kp_set, ds, metric, targets)
    
    fig.text(.5, .737, 'ASQA' if ds == 'asqa' else 'SQuAD 2.0',
             ha='center', va='center', fontsize=17,
             weight='bold', color='#162A43')
    fig.text(.5, .985, 'ORANGE PI 5 PLUS', ha='center', va='top',
             fontsize=21, weight='bold', color='#162A43')
    colors = [Patch(facecolor=tint(COLOR[t]), edgecolor=COLOR[t], linewidth=1.7,
                    label=LABELS[t]) for t in targets]
    fig.legend(handles=colors, ncol=min(len(targets), 5), loc='upper center',
               bbox_to_anchor=(.5, .911), fontsize=13.0,
               handlelength=2.3, handleheight=1.12,
               columnspacing=2.0, labelspacing=1.1,
               frameon=False)
    model_legend = [
        Patch(facecolor='#D9E2EB', edgecolor='#53677B', label='Qwen 2.5 7B'),
        Patch(facecolor='#D9E2EB', edgecolor='#53677B', hatch='///', label='Mistral 7B'),
        Patch(facecolor='none', edgecolor='#53687A', linestyle='--', linewidth=1.5, label='KP'),
    ]
    fig.legend(handles=model_legend, loc='upper center', ncol=3,
               bbox_to_anchor=(.5, .795), fontsize=12.0,
               frameon=False, handlelength=2.15, handleheight=1.12,
               columnspacing=2.0)
    path = FIGURES / scope / ds / f'{metric}.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name('__temp_' + path.name)
    try:
        fig.savefig(temp_path, dpi=190, facecolor='white')
        temp_path.replace(path)
    finally:
        plt.close(fig)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kp = load_serial_kp()
    df, inv = sources(kp)
    if df.empty:
        raise RuntimeError('Nessuna metrica numerica letta. Controlla i percorsi baseline/FI.')
    inv.to_csv(OUT/'INVENTARIO.csv', index=False, encoding='utf-8-sig')
    df.to_csv(OUT/'DATI_PLOT.csv', index=False, encoding='utf-8-sig')
    coverage = []
    for ds in QIDS:
        for model in MODELS:
            for delay in (0, 0.5, 3, 25, 65):
                part = df[(df.dataset == ds) & (df.model == model) & (df.delay == delay)]
                for metric in COMMON + SPECIFIC[ds]:
                    values = pd.to_numeric(part.get(metric, pd.Series(dtype=float)), errors='coerce')
                    coverage.append(dict(dataset=ds, model=model, delay=delay,
                                         metric=metric, n_valori=int(values.notna().sum())))
    pd.DataFrame(coverage).to_csv(OUT/'COPERTURA_METRICHE.csv',index=False,encoding='utf-8-sig')
    for ds in QIDS:
        for metric in COMMON + SPECIFIC[ds]:
            for scope, targets in [('completo',TARGETS), *PHASES.items()]:
                path = make_figure(df,inv,kp,metric,scope,targets,ds)
                print('CREATO',path.relative_to(OUT),flush=True)
    print('\nRISULTATI:', OUT, flush=True)
    print('KP da seriale:', len(kp), ' | righe numeriche FI a 65 s: 0', flush=True)
    print('ATTENZIONE: Mistral 0,5-25 s senza audit esterno e metriche NLP non calcolate resta indicato nella COPERTURA_METRICHE.csv.', flush=True)
    print('NOTA Qwen/ASQA GEM sync 65 s: evidenza seriale della campagna _rep10, non _stall1b.', flush=True)


if __name__ == '__main__':
    main()
