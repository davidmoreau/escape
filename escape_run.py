#!/usr/bin/env python3
"""
escape_run.py — the construct-salmon escape on frozen Centaur (NeSI)
====================================================================
Reuses the pilot's PROVEN infrastructure (PEFT + bitsandbytes 4-bit load of
meta-llama/Meta-Llama-3.1-70B + Centaur adapter; masked-label NLL over the
response tokens between " <<" and ">>"; Psych-101-test). Frozen weights only.

Two mechanisms (run either; run both for convergent evidence):

  --mode gauge_prefix   (convergent, cheap)
     Prepend a one-sentence construct label (as in the pilot). Efficient design:
     evaluate each experiment ONCE per candidate label; assemble the inherited
     score, the unitary score, and an arbitrarily large GAUGE ORBIT (marginal-
     preserving label reshuffles) by table lookup at zero extra model cost.
     Q: does the inherited taxonomy beat its gauge transforms?  (pilot suggests
     the prefix lever is weak — this quantifies it against a null band.)

  --mode transfer       (primary, stronger lever)
     In-context transfer: condition a held-out target trial on example trials
     from the SAME task (power ceiling / positive control), the SAME construct
     (within), or OTHER constructs (between). transfer_ratio = gain_between /
     gain_within. ~1 => gauge boundary; <1 => a real joint. Gauge-shuffled
     constructs give the null band. same-task gain > 0 proves the lever has power.

Firewall: no fine-tuning, no corpus building, no partition search. If same-task
gain ~ 0, the mechanism is underpowered and the null is uninformative — report it.

Author: D. Moreau / K. Wiebels.
"""
from __future__ import annotations
import argparse, json, os, re, sys, hashlib, random
import numpy as np

# ------------------------------------------------------------------ config
AP = argparse.ArgumentParser()
AP.add_argument("--mode", choices=["gauge_prefix", "transfer", "geometry"], required=True)
AP.add_argument("--taxonomy", choices=["domain", "miyake"], default="domain",
                help="domain=paradigm k=5 over Psych-101-test; miyake=EF triad (use train)")
AP.add_argument("--dev", action="store_true", help="Minitaur-8B, tiny sample")
AP.add_argument("--out", default="escape_results.json")
AP.add_argument("--dataset", default="marcelbinz/Psych-101-test")
AP.add_argument("--split", default="test")
AP.add_argument("--max_seq_len", type=int, default=32768)
AP.add_argument("--n_holdout", type=int, default=30, help="target participants/experiment")
AP.add_argument("--n_ctx_participants", type=int, default=4, help="context donors/experiment")
AP.add_argument("--m_context", type=int, default=6, help="in-context example trials")
AP.add_argument("--ctx_budget", type=int, default=6000, help="max context tokens")
AP.add_argument("--n_gauge", type=int, default=1000, help="gauge reshuffles (prefix/geometry: free)")
AP.add_argument("--n_gauge_transfer", type=int, default=1, help="transfer: gauge relabelings averaged per target (1 = original)")
AP.add_argument("--exclude_same_paper", action="store_true", default=True,
                help="transfer: drop context tasks from the SAME paper family as the target (removes the same-paper text confound)")
AP.add_argument("--allow_same_paper", dest="exclude_same_paper", action="store_false",
                help="reproduce the earlier, unguarded behavior")
AP.add_argument("--gauge_level", choices=["task","family"], default="family",
                help="geometry: permute labels per task, or per paper family. family = correct null (keeps same-paper siblings together); note it preserves the FAMILY-label multiset, so task-level marginals vary with family size")
AP.add_argument("--collapse_families", action="store_true",
                help="geometry: average embeddings within a paper family so each paper contributes one point")
AP.add_argument("--n_embed_participants", type=int, default=8, help="geometry: transcripts averaged per task")
AP.add_argument("--embed_tokens", type=int, default=2048, help="geometry: tokens per transcript for embedding")
AP.add_argument("--embed_scope", choices=["full", "instructions"], default="full",
                help="geometry: embed full transcript, or instructions-only (surface-feature control)")
AP.add_argument("--seed", type=int, default=20260609)
ARGS = AP.parse_args()

# select taxonomy module (both expose: CONSTRUCT_LABELS, label_sentence, build)
if ARGS.taxonomy == "domain":
    import partition_domain as tax
else:
    import partition_miyake as tax

BASE_FULL, ADPT_FULL = "meta-llama/Meta-Llama-3.1-70B", "marcelbinz/Llama-3.1-Centaur-70B-adapter"
BASE_DEV,  ADPT_DEV  = "meta-llama/Llama-3.1-8B",       "marcelbinz/Llama-3.1-Minitaur-8B-adapter"
BASE, ADPT = (BASE_DEV, ADPT_DEV) if ARGS.dev else (BASE_FULL, ADPT_FULL)
UNITARY_SENT = "The following task measures the participant's cognitive ability.\n"

random.seed(ARGS.seed); np.random.seed(ARGS.seed)
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

# ------------------------------------------------------------------ model (frozen, pilot route)
def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb,
                                                 device_map="auto", token=HF_TOKEN)
    model = PeftModel.from_pretrained(model, ADPT, token=HF_TOKEN)
    model.eval()
    tok = AutoTokenizer.from_pretrained(ADPT, token=HF_TOKEN)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    return model, tok

# ------------------------------------------------------------------ NLL (pilot's masked-label method)
def build_labels(ids, rs, re_):
    """Score only tokens between response-start (rs) and response-end (re_) id-subsequences."""
    labels = [-100]*len(ids); j = 0
    while j < len(ids):
        if ids[j:j+len(rs)] == rs:
            k = j+len(rs)
            while k < len(ids):
                if ids[k:k+len(re_)] == re_:
                    for m in range(j+len(rs), k): labels[m] = ids[m]
                    j = k+len(re_); break
                k += 1
            else: j += 1
        else: j += 1
    return labels

# ------------------------------------------------------------------ data
CHOICE_RE = re.compile(r"<<(.*?)>>", re.DOTALL)
def split_trials(text):
    trials, start = [], 0
    for m in CHOICE_RE.finditer(text):
        trials.append(text[start:m.end()]); start = m.end()
    return trials

def family_of(exp):
    """Paper family, e.g. 'schulz2020finding/exp3.csv' -> 'schulz2020finding'.
    Sibling experiments share instructions/format almost verbatim and always share a
    construct label, so they confound within- vs between-construct comparisons."""
    return str(exp).split("/")[0]

def hash_bucket(pid, mod=100):
    return int(hashlib.md5(str(pid).encode()).hexdigest(), 16) % mod

def load_data():
    """Enumerate experiments present in the dataset, let the taxonomy pick+label
    the subset, and group rows. Returns (exps, by_exp, assign)."""
    from datasets import load_dataset
    ds = load_dataset(ARGS.dataset, split=ARGS.split, token=HF_TOKEN)
    all_present = sorted({(r.get("experiment") or r.get("task") or "").split(":")[0]
                          for r in ds} - {""})
    exps, assign = tax.build(all_present)            # domain: k=5 map; miyake: EF triad
    if ARGS.dev: exps = exps[:6]; assign = {e: assign[e] for e in exps}
    by_exp = {e: [] for e in exps}
    for r in ds:
        e = r.get("experiment") or r.get("task") or ""
        for ex in exps:
            if e.startswith(ex): by_exp[ex].append(r); break
    return exps, by_exp, assign

def participants(rows, lo, hi, n):
    ps = [r for r in rows if lo <= hash_bucket(r["participant"]) < hi]
    random.shuffle(ps); return ps[:n]

# ============================================================ MODE: gauge_prefix
def run_gauge_prefix(model, tok):
    import torch
    device = next(model.parameters()).device
    rs = tok(" <<").input_ids[1:]; re_ = tok(">>").input_ids[1:]
    exps, by_exp, assign_inh = load_data()
    label_opts = {"BASE": ""} | {c: tax.label_sentence(c) for c in tax.CONSTRUCT_LABELS} | {"UNI": UNITARY_SENT}

    # table[exp][label_key] = mean NLL over holdout trials with that prefix
    table = {}
    for ei, e in enumerate(exps):
        print(f"[gauge_prefix] {ei+1}/{len(exps)} {e}", flush=True)
        table[e] = {}
        holdout = participants(by_exp[e], 20, 60, ARGS.n_holdout if not ARGS.dev else 3)
        for key, prefix in label_opts.items():
            tot, n = 0.0, 0
            for p in holdout:
                enc = tok(prefix + p["text"], return_tensors="pt", truncation=True, max_length=ARGS.max_seq_len)
                ids = enc["input_ids"][0].tolist()
                lab = build_labels(ids, rs, re_); nresp = sum(l != -100 for l in lab)
                if nresp == 0: continue
                with torch.no_grad():
                    loss = model(input_ids=enc["input_ids"].to(device),
                                 labels=torch.tensor([lab], device=device)).loss.item()
                tot += loss*nresp; n += nresp
            table[e][key] = tot/n if n else float("nan")
        torch.cuda.empty_cache()

    def score(assign):  # assign: exp -> construct key
        v = [table[e]["BASE"] - table[e][assign[e]] for e in exps if not np.isnan(table[e][assign[e]])]
        return float(np.mean(v))                                 # mean NLL improvement over baseline
    inh_gain = score(assign_inh)
    uni_gain = score({e: "UNI" for e in exps})
    labs = np.array([assign_inh[e] for e in exps])
    gauge = []
    for s in range(ARGS.n_gauge):
        perm = np.random.default_rng(1000+s).permutation(labs)
        gauge.append(score({e: perm[i] for i, e in enumerate(exps)}))
    gauge = np.array(gauge)
    pct = float((gauge < inh_gain).mean())
    out = {"mode": "gauge_prefix", "inherited_gain": inh_gain, "unitary_gain": uni_gain,
           "gauge_gain": {"median": float(np.median(gauge)), "p10": float(np.percentile(gauge,10)),
                          "p90": float(np.percentile(gauge,90))},
           "inherited_percentile_in_gauge": pct, "n_experiments": len(exps)}
    return out

# ============================================================ MODE: transfer
def context_text(by_exp, exps, target_exp, assign, mode, m):
    """Sample m in-context trial snippets. mode: same|within|between (by `assign`)."""
    tconst = assign[target_exp]; pool = []
    tfam = family_of(target_exp)
    for e in exps:
        if mode == "same" and e != target_exp: continue
        if mode == "within" and (e == target_exp or assign[e] != tconst): continue
        if mode == "between" and assign[e] == tconst: continue
        # same-paper siblings share near-identical text AND always share a label, so they
        # would inflate 'within' relative to 'between'; drop them from context pools.
        if mode in ("within", "between") and ARGS.exclude_same_paper and family_of(e) == tfam:
            continue
        for p in participants(by_exp[e], 0, 20, ARGS.n_ctx_participants):   # context bucket
            pool += split_trials(p["text"])[:3]
    random.shuffle(pool)
    return "".join(pool[:m])

def run_transfer(model, tok):
    import torch
    device = next(model.parameters()).device
    rs = tok(" <<").input_ids[1:]; re_ = tok(">>").input_ids[1:]
    bos = tok.bos_token_id
    import time; t0 = time.time()
    exps, by_exp, inherited = load_data()
    inh_labs = np.array([inherited[e] for e in exps])
    gauges = []                                    # one or more marginal-preserving relabelings
    for gi in range(ARGS.n_gauge_transfer):        # default 1 == original single-shuffle gauge
        perm = np.random.default_rng(ARGS.seed + gi).permutation(inh_labs)
        gauges.append({e: perm[i] for i, e in enumerate(exps)})

    def cond_nll(ctx_text, tgt_seg):
        tgt_ids = tok(tgt_seg, add_special_tokens=False).input_ids
        tgt_lab = build_labels(tgt_ids, rs, re_)
        if sum(l != -100 for l in tgt_lab) == 0: return None
        if ctx_text:
            ctx_ids = tok(ctx_text, add_special_tokens=False).input_ids[-ARGS.ctx_budget:]
        else:
            ctx_ids = []
        ids = [bos] + ctx_ids + tgt_ids
        lab = [-100]*(1+len(ctx_ids)) + tgt_lab
        with torch.no_grad():
            return model(input_ids=torch.tensor([ids], device=device),
                         labels=torch.tensor([lab], device=device)).loss.item()

    keys = ["same", "within", "between", "gauge_within", "gauge_between"]
    records = []                       # one dict of per-condition gains per target trial
    m = ARGS.m_context
    for ei, e in enumerate(exps):
        for p in participants(by_exp[e], 20, 60, ARGS.n_holdout if not ARGS.dev else 3):
            trials = split_trials(p["text"])
            if len(trials) < 3: continue
            tgt = trials[-1]
            base = cond_nll("", tgt)
            if base is None: continue
            rec = {}
            # POWER ANCHOR: the target participant's OWN preceding trials (same stimulus->
            # response mapping) -> genuinely informative, a clean ceiling (fixes the
            # cross-participant mapping confound that flattened the old "same" condition).
            own_ctx = "".join(trials[max(0, len(trials) - 1 - m):-1])
            for key, mode in [("same", None), ("within", "within"), ("between", "between")]:
                ctx = own_ctx if key == "same" else context_text(by_exp, exps, e, inherited, mode, m)
                if not ctx: continue
                nll = cond_nll(ctx, tgt)
                if nll is not None: rec[key] = base - nll
            # gauge conditions, averaged over relabelings (n_gauge_transfer; default 1)
            for gkey, mode in [("gauge_within", "within"), ("gauge_between", "between")]:
                vals = []
                for gass in gauges:
                    ctx = context_text(by_exp, exps, e, gass, mode, m)
                    if not ctx: continue
                    nll = cond_nll(ctx, tgt)
                    if nll is not None: vals.append(base - nll)
                if vals: rec[gkey] = float(np.mean(vals))
            if rec: rec["_exp"] = e; records.append(rec)
        torch.cuda.empty_cache()
        print(f"[transfer] {ei+1}/{len(exps)} {e}  records={len(records)}  {time.time()-t0:.0f}s", flush=True)

    col = lambda k: np.array([r[k] for r in records if k in r], float)
    g = {k: (float(col(k).mean()) if col(k).size else float("nan")) for k in keys}
    # sign-robust statistic: within-minus-between transfer ADVANTAGE, inherited vs gauge.
    adv_inh   = g["within"] - g["between"]
    adv_gauge = g["gauge_within"] - g["gauge_between"]
    # paired bootstrap over complete-case target trials for the salmon statistic
    comp = [r for r in records if all(k in r for k in ["within","between","gauge_within","gauge_between"])]
    rng = np.random.default_rng(ARGS.seed)
    boot = []
    if comp:
        # CLUSTERED bootstrap: trials are nested within experiments, so resample
        # experiments (not trials); a trial-level bootstrap understates the interval.
        by_e = {}
        for r in comp:
            by_e.setdefault(r.get("_exp", "?"), []).append(
                [r["within"], r["between"], r["gauge_within"], r["gauge_between"]])
        clusters = [np.array(v, float) for v in by_e.values()]
        for _ in range(2000):
            pick = [clusters[i] for i in rng.integers(0, len(clusters), len(clusters))]
            s = np.vstack(pick)
            ai = s[:,0].mean() - s[:,1].mean(); ag = s[:,2].mean() - s[:,3].mean()
            boot.append(ai - ag)
    boot = np.array(boot) if boot else np.array([np.nan])
    ci = [float(np.percentile(boot,2.5)), float(np.percentile(boot,97.5))]
    diff = float(adv_inh - adv_gauge)
    if np.isnan(diff): verdict = "insufficient data"
    elif ci[0] <= 0 <= ci[1]:            verdict = "GAUGE (inherited boundary no better than reshuffle)"
    elif ci[0] > 0:                      verdict = "REAL JOINT (inherited within>between beyond gauge)"
    else:                                verdict = "inverted (gauge > inherited) — inspect"
    denom = g["same"] if g["same"] > 1e-9 else float("nan")
    try:                                   # per-trial records for distribution plots
        import csv, os
        rp = os.path.splitext(ARGS.out)[0] + "_records.csv"
        cols = ["_exp"] + keys
        with open(rp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader()
            for r in records: w.writerow(r)
        print("[transfer] wrote per-trial records ->", rp, flush=True)
    except Exception as e:
        print("[transfer] could not write records:", e, flush=True)

    out = {"mode": "transfer", "gains": g,
           "same_task_gain_POWER_CHECK": g["same"], "lever_has_power": bool(g["same"] > 0),
           "transfer_advantage": {"inherited": adv_inh, "gauge": adv_gauge, "diff": diff, "ci95": ci},
           "salmon_verdict": verdict,
           "normalized_to_ceiling": {"within": g["within"]/denom, "between": g["between"]/denom},
           "n": {k: int(col(k).size) for k in keys}, "n_complete": len(comp),
           "n_clusters_experiments": len({r.get("_exp") for r in comp}), "bootstrap": "clustered by experiment",
           "exclude_same_paper": bool(ARGS.exclude_same_paper)}
    return out

# ============================================================ MODE: geometry (RSA)
def run_geometry(model, tok):
    """Read-only representational escape: does the inherited partition fit Centaur's
    task-embedding geometry better than gauge relabelings? Independent of NLL-lever power."""
    import torch
    from sklearn.metrics import silhouette_score
    device = next(model.parameters()).device
    exps, by_exp, inherited = load_data()
    U, kept = [], []                       # only keep tasks with >=1 embedding (skip empties)
    for ei, e in enumerate(exps):
        if ei % 10 == 0: print(f"[geometry] {ei+1}/{len(exps)}", flush=True)
        vecs = []
        for p in participants(by_exp[e], 20, 60, ARGS.n_embed_participants if not ARGS.dev else 2):
            # surface-feature control: 'instructions' embeds only the task preamble
            # (text before the first choice), i.e. format/wording without behaviour.
            txt = p["text"] if ARGS.embed_scope == "full" else p["text"].split("<<", 1)[0]
            enc = tok(txt, return_tensors="pt", truncation=True,
                      max_length=ARGS.embed_tokens).to(device)
            with torch.no_grad():
                hs = model(**enc, output_hidden_states=True).hidden_states[-1][0]  # [seq, d]
            vecs.append(hs.mean(0).float().cpu().numpy())
        if vecs:
            U.append(np.mean(vecs, 0)); kept.append(e)
        torch.cuda.empty_cache()
    U = np.stack(U); U /= (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
    if ARGS.collapse_families:                      # one point per paper family
        fams = sorted({family_of(e) for e in kept})
        U = np.stack([U[[i for i, e in enumerate(kept) if family_of(e) == f]].mean(0) for f in fams])
        U /= (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
        kept = [next(e for e in kept if family_of(e) == f) for f in fams]
    D = np.clip(1.0 - U @ U.T, 0, None); np.fill_diagonal(D, 0.0)   # cosine distance matrix
    labs = np.array([inherited[e] for e in kept])
    fam_of_kept = [family_of(e) for e in kept]
    def sil(labels):
        if len(set(labels)) < 2: return float("nan")
        try: return float(silhouette_score(D, labels, metric="precomputed"))
        except Exception: return float("nan")
    inh = sil(labs)
    def permute(rng):
        """task-level: shuffle labels freely (breaks same-paper clustering, so the null is
        easier to beat and the inherited map wins trivially). family-level: shuffle which
        FAMILY gets which label, keeping siblings together. Family-level preserves the
        family-label multiset; task-level marginals vary because families differ in size."""
        if ARGS.gauge_level == "task":
            return rng.permutation(labs)
        fams = sorted(set(fam_of_kept))
        flab = {f: labs[[i for i, g in enumerate(fam_of_kept) if g == f][0]] for f in fams}
        perm = rng.permutation([flab[f] for f in fams])
        m = {f: perm[i] for i, f in enumerate(fams)}
        return np.array([m[g] for g in fam_of_kept])
    gauge = np.array([s for s in (sil(permute(np.random.default_rng(3000+i)))
                                  for i in range(ARGS.n_gauge)) if not np.isnan(s)])
    pct = float((gauge < inh).mean()) if gauge.size else float("nan")
    return {"mode": "geometry", "inherited_silhouette": inh,
            "gauge_silhouette": {"median": float(np.median(gauge)) if gauge.size else float("nan"),
                                 "p10": float(np.percentile(gauge,10)) if gauge.size else float("nan"),
                                 "p90": float(np.percentile(gauge,90)) if gauge.size else float("nan"),
                                 "values": [float(x) for x in gauge]},   # full null, for the figure
            "inherited_percentile_in_gauge": pct, "n_tasks": len(kept),
            "embed_scope": ARGS.embed_scope, "gauge_level": ARGS.gauge_level,
            "collapse_families": bool(ARGS.collapse_families)}

# ------------------------------------------------------------------ main
def main():
    model, tok = load_model()
    out = ({"gauge_prefix": run_gauge_prefix, "transfer": run_transfer,
            "geometry": run_geometry}[ARGS.mode])(model, tok)
    with open(ARGS.out, "w") as f: json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    if ARGS.mode == "transfer":
        if not out.get("lever_has_power", False):
            print("\n*** WARNING: power anchor (own-history) gain <= 0 -> the in-context lever "
                  "is UNDERPOWERED. Increase --m_context / --ctx_budget or revisit before "
                  "trusting any null. ***")
        ta = out["transfer_advantage"]
        print(f"\nINTERPRETATION: power {'OK' if out['lever_has_power'] else 'FAIL'} "
              f"(own-history gain={out['same_task_gain_POWER_CHECK']:.3f}). "
              f"within-between advantage: inherited={ta['inherited']:.3f} vs gauge={ta['gauge']:.3f}; "
              f"diff={ta['diff']:.3f} 95%CI[{ta['ci95'][0]:.3f},{ta['ci95'][1]:.3f}] -> {out['salmon_verdict']}.")
    elif ARGS.mode == "geometry":
        pct = out["inherited_percentile_in_gauge"]
        v = ("GAUGE (geometry does not privilege the inherited partition)" if pct < 0.9
             else "inherited partition matches Centaur's embedding geometry above gauge")
        print(f"\nINTERPRETATION: inherited silhouette={out['inherited_silhouette']:.3f} at "
              f"{pct*100:.0f}th percentile of the gauge orbit -> {v}.")
    else:
        print("\nINTERPRETATION: if inherited_gain sits inside gauge_gain [p10,p90] "
              "(percentile ~0.5), the taxonomy helps no more than random relabelings.")

if __name__ == "__main__":
    main()
