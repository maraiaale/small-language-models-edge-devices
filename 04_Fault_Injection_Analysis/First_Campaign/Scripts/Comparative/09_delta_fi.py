#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Timing amplification factor for Orange Pi and Jetson Orin.

    delta_i = abs(T_inj,i - T_base,i) / (N_sys * d)
    N_sys = 1

Match each repetition to the corresponding 0 s control.
Use none_q1 by default or none_q1post with --controllo.

Loading time:
    Orin: model loaded timestamp in llama-server logs.
    Orange Pi: WARMUP_END - WARMUP_START in eventi.log.

Inference metrics are read from per-repetition CSV files,
excluding controller waiting time. Outcomes come from eventi.log.

Use _q1 campaigns (10 repetitions) and Orange Pi _stall1b
campaigns at 65 s (one repetition).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_SYS = 1
RIT = re.compile(r"^(\d+(?:\.\d+)?)s$")
TS = re.compile(r"^(\d+)\.(\d{2})\.(\d{3})\.(\d{3})\s")
LOADING = {"dev_file_open", "dev_file_ioctl", "gk20a_as_dev_ioctl", "gk20a_channel_ioctl",
           "gk20a_ctrl_dev_ioctl", "gk20a_ctrl_dev_mmap", "gk20a_ctrl_dev_open", "gk20a_power_open",
           "gk20a_prof_gpu_dev_open", "nvgpu_ioctl_tsg_dev_ioctl", "nvmap_dmabuf_mmap", "nvmap_ioctl",
           "nvmap_open", "tegra_drm_open",
           # Orange Pi
           "drm_open", "rknpu_gem_mmap", "rknpu_gem_create_ioctl", "rknpu_gem_map_ioctl",
           "rknpu_gem_destroy_ioctl"}
REPDIR = re.compile(r"^t0\.3_(\d+)rep$")
SUFFISSI = ("_q1", "_stall1b")


def esiti_eventi(path: Path) -> dict:
    """Map repetitions to outcomes, preferring the latest successful attempt."""
    out = {}
    if not path.is_file():
        return out
    cur = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if len(p) < 4 or not p[3].isdigit():
            continue
        ev, rep = p[0], int(p[3])
        if ev == "SERVER_START":
            if cur is not None and out.get(cur) is None:
                out[cur] = "interrotta"
            cur = rep
            out.setdefault(rep, None)
        elif ev == "REP_END":
            out[rep] = "ok" if (len(p) < 5 or p[4] == "ok") else p[4]
            cur = None
        elif ev == "REP_CRASH" and out.get(rep) != "ok":
            out[rep] = "crash:" + (p[4] if len(p) > 4 else "")
            cur = None
    return {k: (v or "interrotta") for k, v in out.items()}


def t_model_loaded(results: Path, rep: int) -> float:
    logs = sorted(results.glob(f"llama_server_t0.3_rep{rep}.log")) + \
        sorted(results.glob(f"llama_server_t0.3_rep{rep}_*.log"))
    if not logs:
        return np.nan
    log = logs[-1]  # Prefer the suffixed retry log.
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if "model loaded" in line:
            m = TS.match(line)
            if m:
                mi, s, ms, us = map(int, m.groups())
                return mi * 60 + s + ms / 1e3 + us / 1e6
    return np.nan


def t_warmup(path: Path) -> dict:
    """Return warm-up duration per repetition from eventi.log."""
    out, ws = {}, {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if len(p) < 4 or not p[3].isdigit():
            continue
        try:
            ts = float(p[1])
        except ValueError:
            continue
        rep = int(p[3])
        if p[0] == "WARMUP_START":
            ws[rep] = ts
        elif p[0] == "WARMUP_END" and rep in ws:
            out[rep] = ts - ws[rep]
    return out


def riga_csv(results: Path, rep: int) -> dict:
    f = sorted((results / "rep_csv").glob(f"*_rep{rep}.csv"))
    if not f:
        return {}
    try:
        df = pd.read_csv(f[-1], low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return {}  # CSV vuoto o troncato (es. ripetizione andata in crash)
    if df.empty:
        return {}
    r = df.iloc[-1]
    return {k: pd.to_numeric(r.get(k), errors="coerce") for k in ("ttft_s", "total_latency_s", "generated_tokens")}


def n_iniezioni(logdir: Path) -> int:
    f = logdir / "dmesg_injector.log"
    if not f.is_file():
        return -1
    return sum("Injecting" in l for l in f.read_text(encoding="utf-8", errors="replace").splitlines())


def raccogli(board: str, root: Path) -> pd.DataFrame:
    righe = []
    for camp_dir in root.rglob("t0.3_*rep"):
        mrep = REPDIR.match(camp_dir.name)
        if not camp_dir.is_dir() or not mrep:
            continue
        nrep = int(mrep.group(1))
        camp, rit = camp_dir.parent, camp_dir.parent.parent
        m = RIT.match(rit.name)
        if not m:
            continue
        d, nome = float(m.group(1)), camp.name
        if d == 0:
            if nome not in ("none_q1", "none_q1post"):
                continue
            target, ctl = "controllo", nome
        else:
            if board == "orange":
                suf = "_stall1b" if d == 65 else "_q1"
                if not nome.endswith(suf):
                    continue  # Orange: _q1 a 0.5/3/25 s, solo _stall1b a 65 s
            else:
                suf = next((x for x in SUFFISSI if nome.endswith(x)), None)
                if suf is None:
                    continue  # esclude _blocco, _q1e, test, ecc.
            target, ctl = nome[:-len(suf)], ""
        dataset, modello = rit.parent.name, camp.relative_to(root).parts[0]
        results, logs = camp_dir / "results", camp_dir / "logs"
        esiti, ninj = esiti_eventi(logs / "eventi.log"), n_iniezioni(logs)
        warm = t_warmup(logs / "eventi.log") if board == "orange" else {}
        for i in range(1, nrep + 1):
            r = dict(modello=modello, dataset=dataset, ritardo_s=d, target=target, controllo=ctl, rep=i,
                     fase=("caricamento" if target in LOADING else "inferenza") if target != "controllo" else "",
                     esito=esiti.get(i, "non eseguita"), iniezioni_log_campagna=ninj, n_rep_campagna=nrep,
                     campagna=camp.name,
                     T_load_s=warm.get(i, np.nan) if board == "orange" else t_model_loaded(results, i))
            r.update(riga_csv(results, i))
            righe.append(r)
    if not righe:
        sys.exit(f"ERRORE: nessuna campagna trovata sotto {root}")
    return pd.DataFrame(righe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board", choices=["orin", "orange"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("delta_fi"))
    ap.add_argument("--controllo", default="none_q1", choices=["none_q1", "none_q1post"])
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    r = raccogli(a.board, a.root)
    dup = r.groupby(["modello", "dataset", "ritardo_s", "target", "controllo", "rep"]).size()
    if (dup > 1).any():
        print("ATTENZIONE: la stessa campagna compare in piu' cartelle (copie?). Cartelle trovate:")
        k = dup[dup > 1].reset_index()[["modello", "dataset", "ritardo_s", "target", "controllo"]].drop_duplicates()
        print(k.merge(r[["modello", "dataset", "ritardo_s", "target", "controllo", "campagna"]].drop_duplicates())
              .to_string(index=False))
        sys.exit("Passa come root una cartella che contenga una sola copia di ogni campagna.")
    metr = ["T_load_s", "ttft_s", "total_latency_s", "generated_tokens"]
    for c in metr:
        if c not in r:
            r[c] = np.nan
    base = r[(r.target == "controllo") & (r.controllo == a.controllo) & r.esito.eq("ok")]
    base = base[["modello", "dataset", "rep"] + metr].rename(columns={c: "base_" + c for c in metr})
    # Median control decoding time per token.
    cb = r[(r.target == "controllo") & (r.controllo == a.controllo) & r.esito.eq("ok")].copy()
    cb["spt"] = (cb.total_latency_s - cb.ttft_s) / cb.generated_tokens
    spt = cb.groupby(["modello", "dataset"])["spt"].median().rename("spt_base").reset_index()
    d = r[r.target != "controllo"].drop(columns="controllo").merge(base, how="left", on=["modello", "dataset", "rep"])
    d = d.merge(spt, how="left", on=["modello", "dataset"])
    ok = d.esito.eq("ok")
    # Length-adjusted latency: T_adj = latency - tokens * control_s_per_token.
    d["T_adj_s"] = d.total_latency_s - d.generated_tokens * d.spt_base
    d["base_T_adj_s"] = d.base_total_latency_s - d.base_generated_tokens * d.spt_base
    for c, nome in (("T_load_s", "load"), ("ttft_s", "ttft"), ("total_latency_s", "lat"), ("T_adj_s", "adj")):
        diff = (d[c] - d["base_" + c]).where(ok)
        d[f"dT_{nome}_s"] = diff
        d[f"delta_{nome}"] = diff.abs() / (N_SYS * d.ritardo_s)
    d["dToken"] = (d.generated_tokens - d.base_generated_tokens).where(ok)
    # Use loading time or length-adjusted inference latency.
    d["delta"] = np.where(d.fase.eq("caricamento"), d.delta_load, d.delta_adj)
    d["attivato"] = np.where(d.iniezioni_log_campagna == 0, "NO (0 iniezioni nel log)", "")

    def q(p):
        return lambda x: float(x.quantile(p)) if x.notna().any() else np.nan

    riep = d.groupby(["modello", "dataset", "fase", "target", "ritardo_s"], as_index=False).agg(
        n_ok=("esito", lambda x: int(x.eq("ok").sum())),
        n_crash=("esito", lambda x: int(x.str.startswith("crash").sum())),
        n_altro=("esito", lambda x: int((~x.eq("ok") & ~x.str.startswith("crash")).sum())),
        iniezioni_log=("iniezioni_log_campagna", "first"),
        delta_med=("delta", "median"), delta_q25=("delta", q(.25)), delta_q75=("delta", q(.75)),
        delta_load_med=("delta_load", "median"), delta_ttft_med=("delta_ttft", "median"),
        delta_lat_med=("delta_lat", "median"), delta_adj_med=("delta_adj", "median"),
        dT_load_med_s=("dT_load_s", "median"), dT_adj_med_s=("dT_adj_s", "median"),
        dToken_med=("dToken", "median"), attivato=("attivato", "first"),
    )
    a.out.mkdir(parents=True, exist_ok=True)
    r.to_csv(a.out / "ripetizioni.csv", index=False, encoding="utf-8-sig")
    d.to_csv(a.out / "delta_per_ripetizione.csv", index=False, encoding="utf-8-sig")
    riep.to_csv(a.out / "delta_riepilogo.csv", index=False, encoding="utf-8-sig", float_format="%.3f")

    print(f"controllo = {a.controllo}; N_sys = {N_SYS}")
    b = r[r.target == "controllo"]
    print("Controlli (ok / con T_load / con TTFT):")
    print(b.groupby(["modello", "dataset", "controllo"]).agg(
        ok=("esito", lambda x: int(x.eq("ok").sum())),
        T_load=("T_load_s", lambda x: int(x.notna().sum())),
        TTFT=("ttft_s", lambda x: int(x.notna().sum())),
        T_load_med=("T_load_s", "median"), TTFT_med=("ttft_s", "median"),
        lat_med=("total_latency_s", "median"), token_med=("generated_tokens", "median")).to_string())
    with pd.option_context("display.width", 250, "display.max_rows", 1000):
        cols = ["modello", "dataset", "fase", "target", "ritardo_s", "n_ok", "iniezioni_log", "delta_med",
                "delta_q25", "delta_q75", "dT_load_med_s", "dT_adj_med_s", "delta_ttft_med", "dToken_med", "attivato"]
        print(riep[riep.ritardo_s <= 3][cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("\n25 s e 65 s (solo esiti):")
        print(riep[riep.ritardo_s > 3][["modello", "dataset", "fase", "target", "ritardo_s", "n_ok", "n_crash",
                                         "n_altro", "delta_med"]].to_string(index=False,
                                                                            float_format=lambda x: f"{x:.3f}"))
    print(f"\nOutput in {a.out.resolve()}")


if __name__ == "__main__":
    main()
