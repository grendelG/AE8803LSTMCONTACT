"""Summarise EKF results + make figures (including 3-second slip case study).
usage: python analyze.py real|synth
"""
import numpy as np, json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

METHODS = ["baseline_td", "baseline", "heuristic", "mlp", "lstm", "oracle"]
NAMES = {"baseline_td": "Original EKF (2b replay)", "baseline": "EKF, continuous updates",
         "heuristic": "Heuristic", "mlp": "MLP", "lstm": "LSTM-MLP", "oracle": "Oracle labels"}
COL = {"baseline_td": "#c9c8c2", "baseline": "#8a8984", "heuristic": "#2a78d6",
       "mlp": "#eb6834", "lstm": "#1baf7a", "oracle": "#eda100"}
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.grid": True, "grid.color": "#ecebe7",
                     "axes.axisbelow": True})


def load(exp):
    rows = []
    for m in METHODS:
        p = ROOT / "results" / f"ekf_{exp}" / f"{m}.json"
        if p.exists():
            rows += json.load(open(p))
    return rows


def add_damage(rows, exp):
    """Synthetic only: RMS / final distance between a run on slipped data and the clean-data baseline run."""
    if exp != "synth":
        return rows
    tr = ROOT / "results" / "ekf_synth" / "traj"; cl = ROOT / "results" / "ekf_real" / "traj"
    for r in rows:
        seed_tag = f"_seed{r['seed']}" if r.get("seed") is not None else ""
        a = np.load(tr / f"{r['method']}{seed_tag}_{r['seq']}_{r['sig_max']}_{r['offset']:+.2f}.npz")
        clean = "baseline_td" if r["method"] == "baseline_td" else "baseline"
        b = np.load(cl / f"{clean}_{r['seq']}_None_{r['offset']:+.2f}.npz")
        n = min(len(a["P"]), len(b["P"]))
        dP = a["P"][:n] - b["P"][:n]
        r["damage"] = float(np.sqrt(np.mean(np.sum(dP ** 2, axis=1))))
        r["damage_final"] = float(np.linalg.norm(dP[-1]))
    return rows


def select_sigma(rows, m):
    """Pick sig_max for method m by mean criterion over the TRAIN sequences (across all seeds & offsets)."""
    if m.startswith("baseline"):
        return None
    sig = sorted({r["sig_max"] for r in rows if r["method"] == m})
    key = "damage" if "damage" in rows[0] else "RPE"
    score = {s: np.mean([r[key] for r in rows if r["method"] == m and r["sig_max"] == s and r["seq"] in TRAIN]) for s in sig}
    return min(score, key=score.get)


def KEYS(rows):
    base = ["ATE", "ATE_yaw", "RPE", "drift"] if "ATE_yaw" in rows[0] else ["ATE", "RPE", "drift"]
    return base + (["damage", "damage_final"] if "damage" in rows[0] else [])


def table(rows, seqs):
    out = {}
    for m in METHODS:
        if not any(r["method"] == m for r in rows):
            continue
        sm = select_sigma(rows, m)
        out[m] = {"sig_max": sm}
        for s in seqs + ["mean_test"]:
            ss = TEST if s == "mean_test" else [s]
            sel = [r for r in rows if r["method"] == m and r["sig_max"] == sm and r["seq"] in ss]
            out[m][s] = {k: (float(np.mean([r[k] for r in sel])), float(np.std([r[k] for r in sel]))) for k in KEYS(rows)}
    return out


def md(tab, exp):
    has_yaw = "ATE_yaw" in next(iter(tab.values()))[TEST[0]]
    L = [f"## Experiment {'A: real LIO labels' if exp=='real' else 'B: synthetic slips'} (test = stair, trail)
",
         f"mean ± std over 5 foot-timing offsets (−40…+40 ms) and 3 training seeds; σ_max chosen on training sequences by {'slip damage' if exp=='synth' else 'RPE'}
",
         "| Method | σ_max | Seq | ATE [m] |" + (" Yaw-ATE [m] |" if has_yaw else "") + " RPE /10 m [m] | Drift [%] |"
         + (" Slip damage RMS [m] | Slip damage final [m] |" if exp == "synth" else ""),
         "|---|---|---|---|" + ("---|" if has_yaw else "") + "---|---|" + ("---|---|" if exp == "synth" else "")]
    for m, d in tab.items():
        for s in TEST + ["mean_test"]:
            v = d[s]
            yaw_col = f" {v['ATE_yaw'][0]:.2f} ± {v['ATE_yaw'][1]:.2f} |" if has_yaw else ""
            L.append(f"| {NAMES[m]} | {d['sig_max'] if d['sig_max'] else '—'} | {s} | {v['ATE'][0]:.2f} ± {v['ATE'][1]:.2f} |{yaw_col} "
                     f"{v['RPE'][0]:.3f} ± {v['RPE'][1]:.3f} | {v['drift'][0]:.2f} ± {v['drift'][1]:.2f} |"
                     + (f" {v['damage'][0]:.2f} ± {v['damage'][1]:.2f} | {v['damage_final'][0]:.2f} ± {v['damage_final'][1]:.2f} |" if "damage" in v else ""))
    return "
".join(L)


def fig_bars(tab, exp):
    ms = list(tab.keys())
    panels = [("ATE", "ATE [m]"), ("RPE", "RPE per 10 m [m]"), ("drift", "Drift [% of path]")]
    if exp == "synth":
        panels = [("damage", "Slip damage, RMS [m]")] + panels
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
    for ax, (k, lab) in zip(axes, panels):
        x = np.arange(len(TEST)); w = 0.8 / len(ms)
        for j, m in enumerate(ms):
            mu = [tab[m][s][k][0] for s in TEST]; sd = [tab[m][s][k][1] for s in TEST]
            xx = x - 0.4 + w / 2 + j * w
            ax.bar(xx, mu, w - 0.02, color=COL[m], label=NAMES[m], yerr=sd, ecolor=INK2, capsize=2, error_kw=dict(lw=0.8))
        ax.set_xticks(x); ax.set_xticklabels(TEST); ax.set_ylabel(lab)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="upper center", ncol=len(ms), bbox_to_anchor=(0.5, 0.93))
    t = "Experiment A — real LIO labels" if exp == "real" else "Experiment B — synthetic slips injected"
    fig.suptitle(f"{t}: test sequences (error bars = std over offsets & seeds)", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    p = ROOT / "figures" / f"ekf_metrics_{exp}.png"; fig.savefig(p, dpi=160); plt.close(fig)
    return p


def fig_slip_case_study(tab, seq="stair"):
    """3-second time-series panel illustrating a single injected slip event and EKF recovery."""
    from synth import inject
    d0 = load_raw(seq)
    _, delta, events = inject(d0, 1000 + SEQS.index(seq))
    if not events:
        return None
    foot_id, t_slip, _ = max(events, key=lambda e: e[2])
    t0, t1 = max(d0["t_ft"][0], t_slip - 1.0), min(d0["t_ft"][-1], t_slip + 2.0)

    t_ft = d0["t_ft"]
    m_ft = (t_ft >= t0) & (t_ft <= t1)
    disp_cm = np.linalg.norm(delta[m_ft, foot_id], axis=1) * 100.0

    t_imu = d0["t_imu"]
    m_imu = (t_imu >= t0) & (t_imu <= t1)
    sdir = ROOT / "results" / "scores_synth"
    sc_heur = np.load(sdir / f"heuristic_{seq}.npy")[m_imu, foot_id]
    sc_mlp = np.load(sdir / f"mlp_{seq}.npy")[m_imu, foot_id]
    sc_lstm = np.load(sdir / f"lstm_{seq}.npy")[m_imu, foot_id]
    sc_orac = np.load(sdir / f"oracle_{seq}.npy")[m_imu, foot_id]

    tr = ROOT / "results" / "ekf_synth" / "traj"; cl = ROOT / "results" / "ekf_real" / "traj"
    b_clean = np.load(cl / f"baseline_{seq}_None_+0.00.npz")

    def err_curve(m, seed_str=""):
        sm = tab[m]["sig_max"]
        a = np.load(tr / f"{m}{seed_str}_{seq}_{sm}_+0.00.npz")
        n = min(len(a["P"]), len(b_clean["P"]))
        t_sub = a["T"][:n]
        mw = (t_sub >= t0) & (t_sub <= t1)
        err = np.linalg.norm(a["P"][:n][mw] - b_clean["P"][:n][mw], axis=1)
        return t_sub[mw] - t0, err

    fig, axes = plt.subplots(3, 1, figsize=(8.0, 6.2), sharex=True)
    axes[0].plot(t_ft[m_ft] - t0, disp_cm, color=INK, lw=1.8)
    axes[0].set_ylabel("Slip Δ(t) [cm]")
    axes[0].set_title(f"3-Second Slip Event Case Study ({seq}, {FEET[foot_id]} foot)", color=INK, fontsize=11)

    tt_imu = t_imu[m_imu] - t0
    axes[1].plot(tt_imu, sc_orac, "--", color=COL["oracle"], lw=1.6, label="Oracle")
    axes[1].plot(tt_imu, sc_heur, color=COL["heuristic"], lw=1.3, label="Heuristic")
    axes[1].plot(tt_imu, sc_mlp, color=COL["mlp"], lw=1.3, label="MLP")
    axes[1].plot(tt_imu, sc_lstm, color=COL["lstm"], lw=1.8, label="LSTM-MLP")
    axes[1].set_ylabel("Reliability s_i(t)")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].legend(frameon=False, ncol=4, fontsize=8.5, loc="lower left")

    for m, sstr in [("baseline", ""), ("heuristic", ""), ("mlp", "_seed0"), ("lstm", "_seed0")]:
        if m not in tab:
            continue
        te, ee = err_curve(m, sstr)
        axes[2].plot(te, ee, color=COL[m], lw=1.8 if m in ("baseline", "lstm") else 1.3, label=NAMES[m])
    axes[2].set_ylabel("Pos. Divergence [m]")
    axes[2].set_xlabel("Time within window [s]")
    axes[2].legend(frameon=False, ncol=2, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    p = ROOT / "figures" / "slip_case_study.png"
    fig.savefig(p, dpi=180); plt.close(fig)
    return p


if __name__ == "__main__":
    exp = sys.argv[1]
    (ROOT / "figures").mkdir(exist_ok=True)
    rows = add_damage(load(exp), exp)
    tab = table(rows, SEQS)
    json.dump(tab, open(ROOT / "results" / f"summary_{exp}.json", "w"), indent=1)
    txt = md(tab, exp)
    open(ROOT / "results" / f"summary_{exp}.md", "w").write(txt)
    print(txt)
    print(fig_bars(tab, exp))
    if exp == "synth":
        cs = fig_slip_case_study(tab, seq="stair")
        if cs:
            print("Saved case study:", cs)
