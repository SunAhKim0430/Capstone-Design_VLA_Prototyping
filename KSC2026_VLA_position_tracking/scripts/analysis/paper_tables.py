"""Reproduce the numbers in the paper (Tables 1-3, Sections 4.2-4.4) from the per-episode records in data/.

    python analysis/paper_tables.py            # writes results/paper_numbers.json and results/paper_tables.md

Definitions (Section 3.2 of the paper)
  episode tau      = (g_delta - g_0)^T u / d  (= along_cm / shift_cm in the CSVs; episodes without a gripper close are excluded)
  policy tau       = median over the policy's episodes (3, 6 and 10 cm pooled unless stated otherwise)
  condition tau    = mean over the three training seeds of the policy tau
  success rate     = mean over the three seeds of the per-policy success rate
  95% intervals    = hierarchical bootstrap, 10,000 resamples: tasks are resampled (shared by all conditions),
                     then training seeds within each condition
"""
import collections
import csv
import json
import pathlib

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data", ROOT / "results"
N_BOOT = 10000
DISTS = (3, 6, 10)
SEEDS = (42, 43, 44)
# order matters for the random-number stream of the bootstrap
CONDS = ["frozen", "last7", "middle7", "first7", "all_r2", "all_r16"]
LABEL = {"frozen": "Frozen", "first7": "First-7 (1-7)", "middle7": "Middle-7 (11-17)", "last7": "Last-7 (22-28)",
         "all_r2": "All layers r2", "all_r16": "All layers r16"}
PAPER_ORDER = ["frozen", "first7", "middle7", "last7", "all_r2", "all_r16"]
POL = {c: [f"{c}_s{s}" for s in SEEDS] for c in CONDS}


def read(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


def num(x):
    return None if x == "" else float(x)


def by_task(rows, value):
    d = collections.defaultdict(list)
    for r in rows:
        v = value(r)
        if v is not None:
            d[int(r["task_id"])].append(v)
    return d


def pc(x):
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


# ------------------------------------------------------------------ bootstrap helpers
class Cells:
    """values[cond] = list over seeds of {task: [episode values]}; condition value = mean over seeds of stat(pooled episodes)."""

    def __init__(self, values):
        self.v = {c: [{t: np.asarray(x, float) for t, x in d.items()} for d in s] for c, s in values.items()}
        self.tasks = sorted({t for c in self.v for d in self.v[c] for t in d})

    def value(self, c, ti, si, stat):
        out = []
        for s in si:
            d = self.v[c][s]
            parts = [d[self.tasks[t]] for t in ti if self.tasks[t] in d]
            x = np.concatenate(parts) if parts else np.array([])
            out.append(stat(x) if len(x) else np.nan)
        return float(np.nanmean(out))

    def point(self, c, stat):
        return self.value(c, range(len(self.tasks)), range(len(self.v[c])), stat)

    def boot(self, stat, pairs, seed=0, shared_draws=False):
        """Differences a - b with 95% intervals. shared_draws=False: seeds are drawn for every condition in CONDS order
        each iteration (pre-registered Object comparison); True: only conditions in self.v, in insertion order."""
        rng = np.random.default_rng(seed)
        nt = len(self.tasks)
        conds = list(self.v)
        dif = {p: [] for p in pairs}
        for _ in range(N_BOOT):
            ti = rng.integers(0, nt, nt)
            si = {c: rng.integers(0, len(self.v[c]), len(self.v[c])) for c in conds}
            vals = {c: self.value(c, ti, si[c], stat) for c in {x for p in pairs for x in p}}
            for a, b in pairs:
                dif[(a, b)].append(vals[a] - vals[b])
        return {f"{a} - {b}": dict(diff=self.point(a, stat) - self.point(b, stat), ci95=pc(dif[(a, b)])) for a, b in pairs}


def paired_boot(A, B, stat, seed=0):
    """A, B: lists over seeds of {task: values}; same tasks and seeds resampled for both."""
    tasks = sorted({t for d in A + B for t in d})
    ns = len(A)

    def val(X, ti, si):
        out = []
        for k in si:
            parts = [X[k][tasks[t]] for t in ti if tasks[t] in X[k]]
            x = np.concatenate([np.asarray(p) for p in parts]) if parts else np.array([])
            out.append(stat(x) if len(x) else np.nan)
        return float(np.nanmean(out))
    a, b = val(A, range(len(tasks)), range(ns)), val(B, range(len(tasks)), range(ns))
    rng = np.random.default_rng(seed)
    dd = []
    for _ in range(N_BOOT):
        ti, si = rng.integers(0, len(tasks), len(tasks)), rng.integers(0, ns, ns)
        dd.append(val(A, ti, si) - val(B, ti, si))
    return dict(a=a, b=b, diff=a - b, ci95=pc(dd))


# ------------------------------------------------------------------ data
STD = read("standard_eval.csv")
OBJ = read("object_shift.csv")
SPA = read("spatial_shift.csv")
DIS = read("distractor_shift.csv")
TWIN = read("twin_bowl_shift.csv")
NOISE = read("noise_baseline.csv")
PROBE = read("position_probe.csv")
LORA_OFF = json.loads((DATA / "lora_off.json").read_text())   # probe R^2 per variant (per-episode rollouts: lora_off_*.csv)
OFF_STD = read("lora_off_standard.csv")
OFF_SHIFT = read("lora_off_shift.csv")

tau_of = lambda r: num(r["along_cm"]) / num(r["shift_cm"]) if r["along_cm"] != "" else None
rows_of = lambda rows, p, **kw: [r for r in rows if r["policy"] == p and all(int(r[k]) in v for k, v in kw.items())]


def std_sr(p, suite, max_trial=None):
    v = [int(r["success"]) for r in STD if r["policy"] == p and r["suite"] == suite and (max_trial is None or int(r["trial"]) < max_trial)]
    return 100 * np.mean(v)


def policy_tau(rows, p, dists=DISTS):
    return float(np.median([t for r in rows_of(rows, p, d_cm=dists) if (t := tau_of(r)) is not None]))


def tau_cells(rows, dists=DISTS):
    return Cells({c: [by_task(rows_of(rows, p, d_cm=dists), tau_of) for p in POL[c]] for c in CONDS})


N, L = {}, []
f2 = lambda x: f"{x:.2f}"
ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"

# ------------------------------------------------------------------ Table 2: success rates and tau
suites = ["spatial", "object", "goal", "long"]
N["table2"] = {}
obj_all, spa_all = tau_cells(OBJ), tau_cells(SPA)
for c in PAPER_ORDER:
    N["table2"][c] = dict(success={s: float(np.mean([std_sr(p, s) for p in POL[c]])) for s in suites},
                          tau_object=obj_all.point(c, np.median), tau_spatial=spa_all.point(c, np.median),
                          tau_object_per_seed=[policy_tau(OBJ, p) for p in POL[c]], tau_spatial_per_seed=[policy_tau(SPA, p) for p in POL[c]])
L += ["## Table 2. Standard success rate (%) and position-tracking ratio tau", "",
      "| Condition | Object | Spatial | Goal | Long | tau Object | tau Spatial |", "|---|---|---|---|---|---|---|"]
for c in PAPER_ORDER:
    t = N["table2"][c]
    L.append(f"| {LABEL[c]} | " + " | ".join(f"{t['success'][s]:.1f}" for s in ["object", "spatial", "goal", "long"])
             + f" | {f2(t['tau_object'])} | {f2(t['tau_spatial'])} |")

# ------------------------------------------------------------------ Section 4.2: differences between layer placements
print("bootstrap: layer-placement differences (Object, Spatial) ...")
pairs = [("first7", "last7"), ("middle7", "last7"), ("first7", "middle7"), ("all_r2", "last7"), ("all_r16", "frozen")]
N["diff_object"] = obj_all.boot(np.median, pairs)
N["diff_spatial"] = spa_all.boot(np.median, [("first7", "last7"), ("middle7", "last7"), ("all_r2", "last7"), ("all_r16", "last7"),
                                             ("frozen", "last7"), ("first7", "middle7"), ("all_r16", "frozen")])
L += ["", "## Section 4.2. Differences in tau (3 distances pooled, hierarchical bootstrap 95%)", "", "| Comparison | Object | Spatial |", "|---|---|---|"]
for k in ["first7 - last7", "middle7 - last7", "first7 - middle7", "all_r2 - last7"]:
    o, s_ = N["diff_object"][k], N["diff_spatial"][k]
    L.append(f"| {k} | {o['diff']:+.2f} {ci(o['ci95'])} | {s_['diff']:+.2f} {ci(s_['ci95'])} |")

# ------------------------------------------------------------------ Table 3: per distance (Object)
N["table3"] = {}
cells_d = {cm: tau_cells(OBJ, (cm,)) for cm in DISTS}
for c in PAPER_ORDER:
    N["table3"][c] = dict(tau={cm: cells_d[cm].point(c, np.median) for cm in DISTS},
                          success_0cm=float(np.mean([std_sr(p, "object", max_trial=5) for p in POL[c]])),
                          success_10cm=float(np.mean([100 * np.mean([int(r["success"]) for r in rows_of(OBJ, p, d_cm=(10,))]) for p in POL[c]])))
print("bootstrap: Last-7 vs Frozen at 10 cm ...")
N["last7_minus_frozen_tau_10cm"] = cells_d[10].boot(np.median, [("last7", "frozen")])["last7 - frozen"]
L += ["", "## Table 3. Object: tau per shift distance and success rate (%)", "",
      "| Condition | tau 3 cm | tau 6 cm | tau 10 cm | success 0 cm | success 10 cm |", "|---|---|---|---|---|---|"]
for c in PAPER_ORDER:
    t = N["table3"][c]
    L.append(f"| {LABEL[c]} | " + " | ".join(f2(t["tau"][cm]) for cm in DISTS) + f" | {t['success_0cm']:.1f} | {t['success_10cm']:.1f} |")
q = N["last7_minus_frozen_tau_10cm"]
L += ["", f"Last-7 - Frozen, tau at 10 cm: {q['diff']:+.2f} {ci(q['ci95'])}"]

# ------------------------------------------------------------------ Section 4.3: tau vs success after the shift (18 policies)
P = [(p, policy_tau(OBJ, p), std_sr(p, "object", max_trial=5), 100 * np.mean([int(r["success"]) for r in rows_of(OBJ, p, d_cm=(10,))]))
     for c in CONDS for p in POL[c]]
tau_, s0, s10 = (np.array([x[i] for x in P]) for i in (1, 2, 3))


def partial(x, y, z):
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return float(stats.pearsonr(rx, ry)[0])


N["tau_vs_success10"] = dict(pearson=float(stats.pearsonr(tau_, s10)[0]), partial_given_success0=partial(tau_, s10, s0))
L += ["", "## Section 4.3. tau vs success after a 10 cm shift (18 policies)", "",
      f"Pearson r = {N['tau_vs_success10']['pearson']:.2f}; partial correlation controlling for 0 cm success = {N['tau_vs_success10']['partial_given_success0']:.2f}"]

# ------------------------------------------------------------------ Table 1: controls
print("bootstrap: controls ...")
N["table1"] = {}
for c in PAPER_ORDER:
    p42 = POL[c][0]
    real = by_task(rows_of(OBJ, p42), tau_of)
    fake = by_task([r for r in NOISE if r["policy"] == p42], lambda r: num(r["tau_noise"]))
    q_noise = paired_boot([real], [fake], np.median)
    tgt = [by_task(rows_of(OBJ, p, d_cm=(6, 10)), tau_of) for p in POL[c]]
    dis = [by_task([r for r in DIS if r["policy"] == p], lambda r: num(r["tau_distractor"])) for p in POL[c]]
    q_dis = paired_boot(tgt, dis, np.median)
    sr_d = [by_task([r for r in DIS if r["policy"] == p], lambda r: float(r["success"])) for p in POL[c]]
    sr_0 = []
    for p in POL[c]:
        keys = {(r["task_id"], r["trial"]) for r in DIS if r["policy"] == p}
        sr_0.append(by_task([r for r in STD if r["policy"] == p and r["suite"] == "object" and (r["task_id"], r["trial"]) in keys], lambda r: float(r["success"])))
    q_sr = paired_boot(sr_d, sr_0, lambda x: 100 * np.mean(x), seed=2)
    tw = [num(r["tau_twin"]) for r in TWIN if r["policy"] == p42 and r["tau_twin"] != ""]
    N["table1"][c] = dict(tau_minus_noise=dict(diff=q_noise["diff"], ci95=q_noise["ci95"]),
                          target_minus_distractor=dict(diff=q_dis["diff"], ci95=q_dis["ci95"]), tau_distractor=q_dis["b"],
                          success_change_distractor_pp=q_sr["diff"], tau_twin=float(np.median(tw)) if tw else None,
                          twin_first_lifted_other=sum(r["first_lifted"] == "other" for r in TWIN if r["policy"] == p42))
L += ["", "## Table 1. Target shift vs control conditions", "",
      "| Condition | tau - tau_noise | tau_target - tau_dis | tau_twin | (tau_dis) | (success change by distractor shift, %p) |", "|---|---|---|---|---|---|"]
for c in PAPER_ORDER:
    t = N["table1"][c]
    L.append(f"| {LABEL[c]} | {t['tau_minus_noise']['diff']:.2f} {ci(t['tau_minus_noise']['ci95'])} | "
             f"{t['target_minus_distractor']['diff']:.2f} {ci(t['target_minus_distractor']['ci95'])} | {t['tau_twin']:+.2f} | "
             f"{t['tau_distractor']:+.2f} | {t['success_change_distractor_pp']:+.1f} |")
L += ["", "tau_noise and tau_twin: seed-42 policy of each condition; tau_target - tau_dis: 3 seeds, 6 and 10 cm."]

# ------------------------------------------------------------------ Section 4.4: probe and LoRA switched off
r2 = collections.defaultdict(dict)
for r in PROBE:
    r2[r["model"]][int(r["layer"])] = float(r["r2"])
N["probe_r2_layer28"] = {c: float(np.mean([r2[p][28] for p in POL[c] if p in r2])) for c in PAPER_ORDER}
N["lora_off"] = []
for v in LORA_OFF:
    p = v["policy"] + ("" if v["lora_off_layers"] == "none" else f"_lora_off_{v['lora_off_layers']}")
    sr0 = 100 * np.mean([int(r["success"]) for r in OFF_STD if r["policy"] == p])
    taus = [t for r in OFF_SHIFT if r["policy"] == p and (t := tau_of(r)) is not None]
    sr_d = {cm: 100 * np.mean([int(r["success"]) for r in OFF_SHIFT if r["policy"] == p and int(r["d_cm"]) == cm]) for cm in DISTS}
    N["lora_off"].append(dict(variant=p, lora_off_layers=v["lora_off_layers"], object_success_0cm=float(sr0),
                              shift_success={cm: float(x) for cm, x in sr_d.items()}, tau_median=float(np.median(taus)),
                              n_tau=len(taus), probe_r2_layer28=v["probe_r2_layer28"]))
L += ["", "## Section 4.4. Probe R2 at layer 28 (seed mean) and LoRA switched off at inference", "",
      "| Condition | R2 layer 28 |", "|---|---|"] + [f"| {LABEL[c]} | {N['probe_r2_layer28'][c]:.2f} |" for c in PAPER_ORDER]
L += ["", "| Policy | LoRA off (paper layers) | Object success 0 cm | success 3 / 6 / 10 cm | tau | R2 layer 28 |", "|---|---|---|---|---|---|"]
for v in N["lora_off"]:
    L.append(f"| {v['variant'].split('_lora_off')[0]} | {v['lora_off_layers']} | {v['object_success_0cm']:.0f} | "
             + " / ".join(f"{v['shift_success'][cm]:.0f}" for cm in DISTS) + f" | {v['tau_median']:.2f} | {v['probe_r2_layer28']:.2f} |")
L += ["", "Switching off layers 1-20 collapses the policy (0% success), so its tau is not interpreted. "
      "`all_r16_s42_replicate` is a separate training run with the same configuration and seed."]

OUT.mkdir(exist_ok=True)
(OUT / "paper_numbers.json").write_text(json.dumps(N, indent=1))
(OUT / "paper_tables.md").write_text("# Paper numbers reproduced from data/\n\nGenerated by `analysis/paper_tables.py`.\n\n" + "\n".join(L) + "\n")
print("\n".join(L))
