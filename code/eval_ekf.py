"""Run every method x seed x sig_max x sequence x timing-offset through the EKF; save raw metrics as JSON.
usage: python eval_ekf.py <experiment: real|synth> <method> [<method> ...] [-j N]
"""
import numpy as np, json, sys
from multiprocessing import Pool
from common import *
from experiment import OFFSETS, SIGMAS


def load_override(exp, seq):
    if exp == "real":
        return None
    from synth import inject
    return inject(load_raw(seq), 1000 + SEQS.index(seq))[0]


def job(a):
    exp, m, seed, s, sm, off = a
    import run_ekf
    from metrics import evaluate
    run_ekf.configure(**(run_ekf.TOUCHDOWN_CFG if m == "baseline_td" else run_ekf.CONTINUOUS_CFG))
    sdir = ROOT / "results" / ("scores" if exp == "real" else "scores_synth")
    if m.startswith("baseline"):
        sc = None
    elif seed is not None:
        sc = np.load(sdir / f"{m}_seed{seed}_{s}.npy")
    else:
        sc = np.load(sdir / f"{m}_{s}.npy")
    run_ekf.FOOT_DT = off
    T, P, Q = run_ekf.run(s, scores=sc, sig_max=sm, fix_timing=True, d_override=load_override(exp, s))
    r = evaluate(s, T, P, Q)
    out = ROOT / "results" / f"ekf_{exp}" / "traj"
    seed_tag = f"_seed{seed}" if seed is not None else ""
    np.savez_compressed(out / f"{m}{seed_tag}_{s}_{sm}_{off:+.2f}.npz", T=T[::10], P=P[::10])
    r.update(seq=s, method=m, seed=seed, sig_max=sm, offset=off)
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()}


if __name__ == "__main__":
    args = sys.argv[1:]
    nw = 16
    if "-j" in args:
        i = args.index("-j"); nw = int(args[i + 1]); del args[i:i + 2]
    exp, methods = args[0], args[1:]
    sdir = ROOT / "results" / ("scores" if exp == "real" else "scores_synth")
    out = ROOT / "results" / f"ekf_{exp}"; (out / "traj").mkdir(exist_ok=True, parents=True)

    jobs = []
    for m in methods:
        seeds = [None]
        if m in ("mlp", "lstm"):
            found = sorted({int(p.stem.split("_seed")[1].split("_")[0]) for p in sdir.glob(f"{m}_seed*_*.npy")})
            if found:
                seeds = found
        for seed in seeds:
            for s in SEQS:
                for sm in ([None] if m.startswith("baseline") else SIGMAS):
                    for off in OFFSETS:
                        jobs.append((exp, m, seed, s, sm, off))

    with Pool(nw) as p:
        rows = p.map(job, jobs, chunksize=1)
    for m in methods:
        json.dump([r for r in rows if r["method"] == m], open(out / f"{m}.json", "w"), indent=0)
        print(m, "done", flush=True)
