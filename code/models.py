"""Train reliability predictors across multiple seeds, run temporal-window ablation, and benchmark CPU latency.

heuristic : rule-based, thresholds grid-searched on the training split
mlp       : current-timestep features -> score (trained across SEEDS)
lstm      : last 0.5 s (50 IMU steps) -> LSTM -> MLP -> score (trained across SEEDS)
"""
import numpy as np, json, time, sys, os
import torch, torch.nn as nn
from common import *
from features import FEATURE_NAMES

torch.set_num_threads(2)
F = len(FEATURE_NAMES)
FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
WIN = 50
SEEDS = [0, 1, 2]
WIN_ABLATION = [1, 5, 15, 30, 50]
VAL_FRAC = 0.2
EXP = os.environ.get("EXP", "real")          # "real" (LIO labels) or "synth" (injected slips)
FEAT = ROOT / ("features" if EXP == "real" else "features_synth")
TAG = "" if EXP == "real" else "_synth"
OUT = ROOT / "results" / f"scores{TAG}"; OUT.mkdir(parents=True, exist_ok=True)


def load(seq):
    r = np.load(FEAT / f"{seq}.npz")
    return r["X"], r["y"]


def split_idx(N):
    cut = int(N * (1 - VAL_FRAC))
    return np.arange(WIN, cut), np.arange(cut + WIN, N)


# ---------------- heuristic ----------------
def heuristic(X, p):
    dev = X[..., FI["dev_norm"]]; tsd = X[..., FI["t_since_td"]]; ns = X[..., FI["n_stance"]]
    s = np.exp(-dev ** 2 / (2 * p["tau"] ** 2))
    s = s * (p["a"] + (1 - p["a"]) * np.minimum(1.0, tsd / p["T"]))
    s = s * np.where(ns <= 2, p["b"], 1.0)
    return np.where(X[..., FI["contact"]] > 0.5, s, 1.0)


def fit_heuristic(train):
    best = None
    for tau in [0.05, 0.1, 0.2, 0.3, 0.5, 0.8]:
        for a in [0.3, 0.5, 0.7, 0.85, 1.0]:
            for T in [0.03, 0.06, 0.1, 0.2]:
                for b in [0.6, 0.75, 0.9, 1.0]:
                    p = dict(tau=tau, a=a, T=T, b=b)
                    err = []; n = 0
                    for X, y, idx in train:
                        yy = y[idx]; m = ~np.isnan(yy)
                        err.append(np.sum((heuristic(X[idx], p)[m] - yy[m]) ** 2)); n += m.sum()
                    mse = sum(err) / n
                    if best is None or mse < best[0]:
                        best = (mse, p)
    return best[1]


# ---------------- networks ----------------
class MLP(nn.Module):
    def __init__(s, h=64):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(F, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(s, x):
        if x.dim() == 3:
            x = x[:, -1]
        return torch.sigmoid(s.net(x)).squeeze(-1)


class LSTMMLP(nn.Module):
    def __init__(s, h=64):
        super().__init__()
        s.lstm = nn.LSTM(F, h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(s, x):
        o, _ = s.lstm(x)
        return torch.sigmoid(s.head(o[:, -1])).squeeze(-1)


def make_samples(data, which):
    S = []
    for sid, (X, y, tr, va) in enumerate(data):
        idx = tr if which == "train" else va
        yy = y[idx]
        k, f = np.nonzero(~np.isnan(yy))
        S.append(np.column_stack([np.full(len(k), sid), idx[k], f]))
    return np.vstack(S)


def batch(datan, S, win):
    Xs = []
    offs = np.arange(-win + 1, 1)
    for sid in np.unique(S[:, 0]):
        m = S[:, 0] == sid
        Xn = datan[sid]
        ti = S[m, 1][:, None] + offs[None, :]
        Xs.append((m, Xn[ti, S[m, 2][:, None]]))
    out = np.zeros((len(S), win, F), np.float32)
    for m, x in Xs:
        out[m] = x
    return torch.from_numpy(out)


def train_net(kind, data, datan, win=None, seed=0, epochs=12, bs=512, max_train=120000):
    torch.manual_seed(seed); np.random.seed(seed)
    if win is None:
        win = WIN if kind == "lstm" else 1
    net = LSTMMLP() if kind == "lstm" else MLP()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    Str, Sva = make_samples(data, "train"), make_samples(data, "val")
    ytr = np.array([data[s][1][t, f] for s, t, f in Str], np.float32)
    yva = torch.tensor([data[s][1][t, f] for s, t, f in Sva])
    Xva = batch(datan, Sva, win)
    best = (1e9, None); log = []
    for ep in range(epochs):
        net.train(); t0 = time.time()
        perm = np.random.permutation(len(Str))[:max_train]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            xb = batch(datan, Str[b], win); yb = torch.from_numpy(ytr[b])
            loss = ((net(xb) - yb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(Xva[i:i + 4096]) for i in range(0, len(Xva), 4096)])
            vl = float(((pv - yva) ** 2).mean())
        log.append(vl)
        print(f"  {kind} (seed={seed}, win={win}) ep{ep} val_mse {vl:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    return net, log


def predict_net(net, Xn, contact, win):
    N = len(Xn)
    out = np.ones((N, 4), np.float32)
    k, f = np.nonzero((contact > 0.5) & (np.arange(N)[:, None] >= win - 1))
    S = np.column_stack([np.zeros(len(k), int), k, f])
    net.eval()
    with torch.no_grad():
        for i in range(0, len(S), 8192):
            xb = batch([Xn], S[i:i + 8192], win)
            out[S[i:i + 8192, 1], S[i:i + 8192, 2]] = net(xb).numpy()
    return out


def label_metrics(pred, y, idx=None):
    if idx is not None:
        pred, y = pred[idx], y[idx]
    m = ~np.isnan(y)
    p, t = pred[m], y[m]
    return dict(MAE=float(np.mean(np.abs(p - t))), RMSE=float(np.sqrt(np.mean((p - t) ** 2))),
                r=float(np.corrcoef(p, t)[0, 1]) if np.std(p) > 0 else 0.0)


def benchmark_latency(hp, mlp_net, lstm_net, n_iters=500):
    """Measure CPU wall-clock inference latency per 4-foot control step (in ms)."""
    x_heur = np.zeros((1, 4, F), dtype=np.float32)
    x_heur[..., FI["contact"]] = 1.0
    x_mlp = torch.zeros((4, 1, F), dtype=torch.float32)
    x_lstm = torch.zeros((4, WIN, F), dtype=torch.float32)
    mlp_net.eval(); lstm_net.eval()

    for _ in range(50):
        _ = heuristic(x_heur, hp)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = heuristic(x_heur, hp)
    ms_heur = (time.perf_counter() - t0) * 1000.0 / n_iters

    with torch.no_grad():
        for _ in range(50):
            _ = mlp_net(x_mlp); _ = lstm_net(x_lstm)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = mlp_net(x_mlp)
        ms_mlp = (time.perf_counter() - t0) * 1000.0 / n_iters

        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = lstm_net(x_lstm)
        ms_lstm = (time.perf_counter() - t0) * 1000.0 / n_iters

    return dict(heuristic_ms=round(ms_heur, 4), mlp_ms=round(ms_mlp, 4), lstm_ms=round(ms_lstm, 4),
                ekf_budget_ms=20.0)


if __name__ == "__main__":
    data = []
    for s in TRAIN:
        X, y = load(s); tr, va = split_idx(len(X)); data.append((X, y, tr, va))
    allX = np.concatenate([X[tr] for X, y, tr, va in data]).reshape(-1, F)
    mu, sd = allX.mean(0), allX.std(0) + 1e-6
    mu[FI["leg0"]:] = 0; sd[FI["leg0"]:] = 1
    np.savez(ROOT / "results" / f"feature_norm{TAG}.npz", mu=mu, sd=sd)
    datan = [((X - mu) / sd).astype(np.float32) for X, y, tr, va in data]

    report = {"seeds": SEEDS}
    hp = fit_heuristic([(X, y, tr) for X, y, tr, va in data])
    print("heuristic params", hp, flush=True)
    report["heuristic_params"] = hp

    nets = {kind: {} for kind in ["mlp", "lstm"]}
    for kind in ["mlp", "lstm"]:
        for seed in SEEDS:
            net, log = train_net(kind, data, datan, seed=seed)
            torch.save(net.state_dict(), ROOT / "results" / f"{kind}_seed{seed}{TAG}.pt")
            if seed == 0:
                torch.save(net.state_dict(), ROOT / "results" / f"{kind}{TAG}.pt")
            nets[kind][seed] = net
            report[f"{kind}_seed{seed}_val_curve"] = log

    # Write per-sequence scores for all seeds + legacy seed-0 filenames
    for s in SEQS:
        X, y = load(s); Xn = ((X - mu) / sd).astype(np.float32)
        contact = X[..., FI["contact"]]
        y = np.where(contact > 0.5, y, np.nan)
        np.save(OUT / f"heuristic_{s}.npy", heuristic(X, hp).astype(np.float32))
        np.save(OUT / f"oracle_{s}.npy", np.nan_to_num(y, nan=1.0).astype(np.float32))

        seed_preds = {kind: [] for kind in ["mlp", "lstm"]}
        for kind, w in [("mlp", 1), ("lstm", WIN)]:
            for seed in SEEDS:
                p = predict_net(nets[kind][seed], Xn, contact, w)
                np.save(OUT / f"{kind}_seed{seed}_{s}.npy", p)
                if seed == 0:
                    np.save(OUT / f"{kind}_{s}.npy", p)
                seed_preds[kind].append(p)

        idx = split_idx(len(X))[1] if s in TRAIN else None
        h_m = label_metrics(heuristic(X, hp), y, idx)
        report[s] = {"split": "validation (last 20%)" if s in TRAIN else "test", "heuristic": h_m}
        for kind in ["mlp", "lstm"]:
            ms = [label_metrics(p, y, idx) for p in seed_preds[kind]]
            report[s][kind] = {k: (float(np.mean([m[k] for m in ms])), float(np.std([m[k] for m in ms])))
                               for k in ["MAE", "RMSE", "r"]}
        print(s, "LSTM test/val r:", report[s]["lstm"]["r"], flush=True)

    json.dump(report, open(ROOT / "results" / f"label_prediction{TAG}.json", "w"), indent=1)

    # Temporal window length ablation (seed 0)
    win_rep = {}
    for w in WIN_ABLATION:
        wnet = nets["lstm"][0] if w == WIN else train_net("lstm", data, datan, win=w, seed=0)[0]
        win_rep[str(w)] = {}
        for s in TEST:
            X, y = load(s); Xn = ((X - mu) / sd).astype(np.float32)
            contact = X[..., FI["contact"]]
            y = np.where(contact > 0.5, y, np.nan)
            p = predict_net(wnet, Xn, contact, w)
            win_rep[str(w)][s] = label_metrics(p, y)
    json.dump(win_rep, open(ROOT / "results" / f"window_ablation{TAG}.json", "w"), indent=1)
    print("Window ablation:", win_rep, flush=True)

    # CPU inference latency benchmark
    lat = benchmark_latency(hp, nets["mlp"][0], nets["lstm"][0])
    json.dump(lat, open(ROOT / "results" / f"inference_latency{TAG}.json", "w"), indent=1)
    print("CPU inference latency (ms):", lat, flush=True)
