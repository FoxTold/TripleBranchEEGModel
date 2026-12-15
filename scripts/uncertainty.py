"""Results with uncertainty for a multi-seed experiment (runs that share a test set).

Sources of uncertainty reported:
  * seed      - std over seeds (training randomness + val carve), per subject and
                of the 9-subject mean
  * test set  - binomial SE of accuracy on the finite test set, sqrt(p(1-p)/n_test)
  * subjects  - between-subject std and 95% CI of the mean (t, n=9) and a
                hierarchical bootstrap (resample subjects, then seeds)
Ensemble = softmax average of the seeds (summary.py headline).

Usage: python scripts/uncertainty.py experiments/<exp> [--out <exp>/uncertainty.md]
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exp_dir")
    p.add_argument("--out", default=None)
    p.add_argument("--n_boot", type=int, default=20000)
    a = p.parse_args()
    exp = Path(a.exp_dir)

    subs = sorted({int(Path(f).parts[-3][1:]) for f in glob.glob(str(exp / "S0*/run_*/metrics.json"))})
    runs = sorted({int(Path(f).parts[-2][4:]) for f in glob.glob(str(exp / "S0*/run_*/metrics.json"))})
    acc = np.full((len(subs), len(runs)), np.nan)
    kap = np.full_like(acc, np.nan)
    ens_acc, ens_kap, n_test, seeds, steps = [], [], [], {}, []
    for i, s in enumerate(subs):
        probs = []
        for j, r in enumerate(runs):
            d = exp / f"S{s:02d}" / f"run_{r:02d}"
            m = json.loads((d / "metrics.json").read_text())
            acc[i, j], kap[i, j] = 100 * m["accuracy"], m["kappa"]
            seeds[r] = m["seed"]
            steps.append(m.get("steps_trained"))
            pr = np.load(d / "predictions.npz")
            probs.append(pr["probs"])
            y = pr["y_true"]
        yp = np.mean(probs, 0).argmax(1)
        ens_acc.append(100 * accuracy_score(y, yp))
        ens_kap.append(cohen_kappa_score(y, yp))
        n_test.append(len(y))
    ens_acc, ens_kap, n_test = map(np.array, (ens_acc, ens_kap, n_test))
    S, R = acc.shape

    def tci(x):
        x = np.asarray(x, float)
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean() - h, x.mean() + h

    rng = np.random.default_rng(0)
    boot = np.empty(a.n_boot)
    for b in range(a.n_boot):
        si = rng.integers(S, size=S)
        ri = rng.integers(R, size=(S, R))
        boot[b] = acc[si[:, None], ri].mean()
    b_lo, b_hi = np.percentile(boot, [2.5, 97.5])

    subj_mean = acc.mean(1)
    seed_means = acc.mean(0)                         # 9-subject mean per seed
    binom_se = 100 * np.sqrt((subj_mean / 100) * (1 - subj_mean / 100) / n_test)
    # SE of the 9-subject mean from test-set sampling alone
    binom_se_mean = np.sqrt((binom_se ** 2).sum()) / S

    L = []
    L.append(f"# Results with uncertainty: `{exp.name}`\n")
    L.append(f"{S} subjects x {R} seeds (seeds {[seeds[r] for r in runs]}), "
             f"test = {n_test[0]} trials/subject, optimizer steps per run "
             f"{min(steps)}-{max(steps)}.\n")
    L.append("## Per subject (accuracy %)\n")
    L.append("| Subject | " + " | ".join(f"seed {seeds[r]}" for r in runs)
             + " | mean ± std (seeds) | ± test-set SE | ensemble | κ mean |")
    L.append("|---|" + "---|" * R + "---|---|---|---|")
    for i, s in enumerate(subs):
        L.append(f"| S{s:02d} | " + " | ".join(f"{x:.1f}" for x in acc[i])
                 + f" | {subj_mean[i]:.1f} ± {acc[i].std(ddof=1):.1f} | ±{binom_se[i]:.1f}"
                 + f" | {ens_acc[i]:.1f} | {kap[i].mean():.3f} |")
    L.append(f"| **mean** | " + " | ".join(f"{x:.2f}" for x in seed_means)
             + f" | **{acc.mean():.2f}** | ±{binom_se_mean:.2f} | **{ens_acc.mean():.2f}**"
             + f" | {kap.mean():.3f} |\n")

    lo, hi = tci(subj_mean)
    elo, ehi = tci(ens_acc)
    L.append("## Summary\n")
    L.append("| Quantity | Value |")
    L.append("|---|---|")
    L.append(f"| Mean accuracy (avg of seeds) | **{acc.mean():.2f}%** |")
    L.append(f"| 95% CI, t over subjects (n={S}) | [{lo:.2f}, {hi:.2f}] |")
    L.append(f"| 95% CI, hierarchical bootstrap (subjects, seeds) | [{b_lo:.2f}, {b_hi:.2f}] |")
    L.append(f"| Between-subject std | {subj_mean.std(ddof=1):.2f} pp |")
    L.append(f"| Seed std of the {S}-subject mean | {seed_means.std(ddof=1):.2f} pp "
             f"(range {seed_means.min():.2f}-{seed_means.max():.2f}) |")
    L.append(f"| Mean per-subject seed std | {acc.std(1, ddof=1).mean():.2f} pp "
             f"(max {acc.std(1, ddof=1).max():.2f}, S{subs[int(acc.std(1, ddof=1).argmax())]:02d}) |")
    L.append(f"| Test-set SE of the mean (binomial) | {binom_se_mean:.2f} pp |")
    L.append(f"| Mean kappa | {kap.mean():.3f} ± {kap.mean(1).std(ddof=1):.3f} (subjects) |")
    L.append(f"| **Ensemble of {R} seeds** | **{ens_acc.mean():.2f}%**, 95% CI [{elo:.2f}, {ehi:.2f}], "
             f"κ {ens_kap.mean():.3f} |")
    text = "\n".join(L) + "\n"
    out = Path(a.out or exp / "uncertainty.md")
    out.write_text(text, encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps({
        "subjects": subs, "seeds": [seeds[r] for r in runs], "acc": acc.tolist(),
        "kappa": kap.tolist(), "ensemble_acc": ens_acc.tolist(), "ensemble_kappa": ens_kap.tolist(),
        "mean_acc": acc.mean(), "ci95_t": [lo, hi], "ci95_boot": [b_lo, b_hi],
        "seed_means": seed_means.tolist(), "binom_se_mean": binom_se_mean,
        "ensemble_mean_acc": ens_acc.mean(), "ensemble_ci95_t": [elo, ehi]}, indent=1))
    try:
        sys.stdout.reconfigure(encoding="utf-8")      # Windows console defaults to cp1252
    except AttributeError:
        pass
    print(text)
    print("->", out)


if __name__ == "__main__":
    main()
