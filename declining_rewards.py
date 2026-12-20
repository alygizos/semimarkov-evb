"""Sensitivity to rewards that decline across repeated loops (Supplementary Section S.10).

The trajectory from M is divided into loops, each beginning with a visit to U1. A return
to U1 through remanufacturing (RM->U1) scales the rewards of all later visits by gamma_RM,
and a return through closed-loop recycling (RC->M->U1) scales them by gamma_RC. Loops are
i.i.d. and each contains at most one U2 visit, so the expected service from M is

    V_M(gamma) = (1 + lambda_G * q) / (1 - a*gamma_RM - b*gamma_RC)        (Eq. S34)

with  a = p_U1,RM * p_RM,U1      (return through remanufacturing, per loop)
      b = (N_M,M - 1) / N_M,U1   (return through RC->M, per loop)
      q = N_M,U2 / N_M,U1        (probability of a U2 visit, per loop)    (Eq. S33)

At gamma_RM = gamma_RC = 1 this reduces to V_M = N_M,U1 + lambda_G N_M,U2 (Eq. 24).

The script regenerates the base ensemble (seed 2026, alpha = 1, 100,000 systems, the same
seed spawning as run_ensemble.py), checks the closed form against the published baseline
and against event-driven Monte Carlo simulation, and writes Table S9 to
results/declining_rewards.csv.

    python declining_rewards.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from lifecycle import sample_transition_matrices, validate_matrices, build_frame, IDX, N_T, STATES

SEED = 2026
N_SYSTEMS = 100_000
LAMBDA_G = 0.5
OUT = Path(__file__).resolve().parent / "results" / "declining_rewards.csv"

seeds = np.random.SeedSequence(SEED).spawn(4)  # same spawning as run_ensemble.py; [0] = alpha_1
rng = np.random.default_rng(seeds[0])
P = sample_transition_matrices(N_SYSTEMS, rng, alpha=1.0)
validate_matrices(P)
df = build_frame(P, lambda_G=LAMBDA_G, lambda_H=1.0)

# --- 1. published baseline and identities ------------------------------------------
print("Baseline check (paper: N_M,M 1.14, N_M,U2 0.368, V* 0.96, share V*>=1 42%)")
print(f"  median N_M,M {df.N_M_M.median():.3f}  N_M,U2 {df.N_M_U2.median():.3f}  "
      f"V* {df.service_ratio.median():.3f}  share>=1 {(df.service_ratio >= 1).mean():.3%}")

a = df.p_U1_RM * df.p_RM_U1
b = (df.N_M_M - 1) / df.N_M_U1
q = df.N_M_U2 / df.N_M_U1
print(f"  identity a+b = 1 - 1/N_M,U1: max abs dev {np.abs(a + b - (1 - 1 / df.N_M_U1)).max():.2e}")
print(f"  q <= 1: max q {q.max():.4f}")


def V(g_rm, g_rc):
    return (1 + LAMBDA_G * q) / (1 - a * g_rm - b * g_rc)


print(f"  closed form at gamma=1 vs V_M: max abs dev {np.abs(V(1, 1) - df.V_M).max():.2e}")


# --- 2. Monte Carlo verification of Eq. (S34) ---------------------------------------
def mc(Pi, g_rm, g_rc, n=200_000, seed=1):
    r = np.random.default_rng(seed)
    cum = np.cumsum(Pi, axis=1)
    state = np.full(n, IDX["U1"])          # M -> U1 with certainty
    w = np.ones(n)
    total = w.copy()                       # first U1 visit, reward 1
    for _ in range(100_000):
        act = np.flatnonzero(state < N_T)
        if act.size == 0:
            break
        u = r.random(act.size)
        prev = state[act]
        nxt = np.minimum((u[:, None] > cum[prev]).sum(axis=1), len(STATES) - 1)
        w[act] *= np.where((prev == IDX["RM"]) & (nxt == IDX["U1"]), g_rm, 1.0)
        w[act] *= np.where((prev == IDX["RC"]) & (nxt == IDX["M"]), g_rc, 1.0)
        total[act] += w[act] * ((nxt == IDX["U1"]) * 1.0 + (nxt == IDX["U2"]) * LAMBDA_G)
        state[act] = nxt
    return total.mean(), total.std() / np.sqrt(n)


print("\nMonte Carlo check (200,000 trajectories per case)")
pick = [int(df.N_M_U1.idxmax()), int((df.N_M_U1 - df.N_M_U1.quantile(0.95)).abs().idxmin()),
        int((df.N_M_U1 - df.N_M_U1.median()).abs().idxmin())]
worst = 0.0
for i in pick:
    for g_rm, g_rc in [(1, 1), (0.8, 0.8), (0.5, 1.0), (1.0, 0.5), (0.0, 0.0)]:
        est, se = mc(P[i], g_rm, g_rc)
        exact = (1 + LAMBDA_G * q[i]) / (1 - a[i] * g_rm - b[i] * g_rc)
        worst = max(worst, abs(est - exact) / se)
        print(f"  sys {i:>6}  N_U1={df.N_M_U1[i]:6.2f}  g=({g_rm},{g_rc})  exact {exact:8.4f}  MC {est:8.4f} +- {se:.4f}")
print(f"  largest |MC - exact| = {worst:.2f} standard errors")

# --- 3. origin of repeated first-life visits ----------------------------------------
rep = df.N_M_U1 - 1
via_rm = a * df.N_M_U1
via_rc = df.N_M_M - 1
print("\nRepeated first-life visits N_M,U1 - 1 (median [5-95%], mean)")
for name, s in [("total", rep), ("via RM->U1", via_rm), ("via RC->M", via_rc)]:
    print(f"  {name:12s} {s.median():.3f} [{s.quantile(.05):.3f}-{s.quantile(.95):.3f}]  mean {s.mean():.3f}")
print(f"  share of all repeated visits via RM (ensemble total): {via_rm.sum() / rep.sum():.1%}")
print(f"  median N_M,U1 {df.N_M_U1.median():.3f} "
      f"[{df.N_M_U1.quantile(.05):.3f}-{df.N_M_U1.quantile(.95):.3f}] vs median N_M,M {df.N_M_M.median():.3f}")

# --- 4. sensitivity grid (Table S9) -------------------------------------------------
rows = []


def add(label, g_rm, g_rc):
    v = V(g_rm, g_rc)
    vs = v / (1 + LAMBDA_G)
    rows.append(dict(case=label, gamma_RM=g_rm, gamma_RC=g_rc,
                     V_med=v.median(), V_q05=v.quantile(.05), V_q95=v.quantile(.95),
                     Vstar_med=vs.median(), share_ge1=(vs >= 1).mean(),
                     rel_loss_med=(1 - v / df.V_M).median(), rel_loss_q95=(1 - v / df.V_M).quantile(.95)))


for g in [1.0, 0.9, 0.8, 0.7, 0.5, 0.0]:
    add("both", g, g)
for g in [0.9, 0.8, 0.7, 0.5, 0.0]:
    add("RM only", g, 1.0)
for g in [0.9, 0.8, 0.7, 0.5, 0.0]:
    add("RC only", 1.0, g)
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(f"\nSensitivity (lambda_G = {LAMBDA_G}; rel_loss = 1 - V(gamma)/V(1) per system)")
print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
OUT.parent.mkdir(exist_ok=True)
res.to_csv(OUT, index=False)
print(f"\nwrote {OUT}")
