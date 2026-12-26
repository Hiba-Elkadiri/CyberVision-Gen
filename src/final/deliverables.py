"""Livrables : exemples 8x8 (réel/A/B/C), tables natives, tableaux comparatifs et figures."""
from __future__ import annotations
import json
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src.final.data import *
from src.final.models import Representation, typed, K, D
from src.final.synth import gan_rows
from src.representations.matrix_8x8_61d import table_to_matrix
R = ROOT / "results/final"; T = {"A": "A_final", "B": "B_final", "C": "C_final"}


def examples():
    o = R / "examples"; o.mkdir(parents=True, exist_ok=True); mx, my = capped("monitor", 40, 7); rep = Representation().fit(capped("fit", 5000, 43)[0])
    src = {"Réel": (mx.astype(float), my)} | {f"Modèle {k}": (typed(a), b) for k, t in T.items() for a, b in [gan_rows(t, {c: 40 for c in range(K)}, 11)]}
    fig, ax = plt.subplots(len(src), K, figsize=(20, 7.4)); npz = {}
    for i, (n, (x, y)) in enumerate(src.items()):
        d = pd.DataFrame(x, columns=FEATURES); d["Classe"] = [SHORT[c] for c in y]; key = n.replace("é", "e").replace("è", "e").replace(" ", "_")
        d.groupby("Classe").head(5).to_csv(o / f"table_{key}.csv", index=False)
        first = [np.flatnonzero(y == c)[0] for c in range(K)]; m, mask = table_to_matrix(rep.encode(x[first]).numpy(), FEATURES); m, mask = np.asarray(m), np.asarray(mask); npz[key] = m
        for c in range(K):
            a = ax[i, c]; im = a.imshow(np.ma.masked_array(m[c].reshape(8, 8), ~mask.reshape(8, 8)), cmap="RdBu_r", vmin=-3, vmax=3); a.set_facecolor("0.6"); a.set_xticks([]); a.set_yticks([])
            if i == 0: a.set_title(SHORT[c].replace("Web Attack", "Web"), fontsize=9)
            if c == 0: a.set_ylabel(n, fontsize=11)
    np.savez_compressed(o / "matrices_8x8.npz", mask=mask, classes=SHORT, features=FEATURES, **npz)
    fig.colorbar(im, ax=ax, shrink=.7, label="valeur (rang gaussien, ajusté sur train_fit)"); fig.suptitle("Matrices 8×8 : 61 caractéristiques + 3 cellules de remplissage masquées (gris)")
    fig.savefig(R / "figures/matrices_8x8.png", dpi=140, bbox_inches="tight"); plt.close(fig)


def history(tags):
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for t in tags:
        h = pd.read_csv(R / f"history/{t}.csv")
        for a, (c, n) in zip(ax, [("wasserstein", "Écart de Wasserstein (critique)"), ("ks", "KS moyenne (train_monitor)"), ("invalides_strict", "Part de lignes invalides (strict)"), ("erreur_totaux", "Écart médian des totaux")]):
            a.plot(h.iter, h[c], "o-", ms=3, label=t); a.set_title(n); a.set_xlabel("itérations du générateur")
    [a.set_ylim(bottom=0) for a in ax]; ax[0].legend(); fig.tight_layout(); fig.savefig(R / "figures/convergence.png", dpi=140); plt.close(fig)


def tables():
    q = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((R / "quality").glob("quality_*.json"))]
    pd.DataFrame([{k: v for k, v in d.items() if not isinstance(v, dict)} for d in q]).round(4).to_csv(R / "comparatif_qualite.csv", index=False)
    pd.DataFrame([{"source": d["source"], "classe": c, **v} for d in q for c, v in d["par_classe"].items()]).round(4).to_csv(R / "comparatif_qualite_par_classe.csv", index=False)


def downstream(split):
    S = pd.read_csv(R / f"downstream/summary_{split}.csv"); order = [s for s in ["reel", "reel+SMOTE", "reel+A", "reel+B", "reel+Bproj", "reel+C"] if s in set(S.scenario)]
    g = S.drop(columns="seed").groupby(["clf", "scenario"]).agg(["mean", "std"]); g.columns = ["_".join(c) for c in g.columns]; g.round(4).to_csv(R / f"downstream/tableau_{split}.csv")
    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    for i, clf in enumerate(("RF", "MLP")):
        for j, m in enumerate(("F1_macro", "rappel_rares", "precision_rares")):
            v = [S[(S.clf == clf) & (S.scenario == s)][m] for s in order]; a = ax[i, j]
            a.bar(order, [u.mean() for u in v], yerr=[u.std() for u in v], color=["0.5", "tab:orange"] + ["tab:blue"] * 4, capsize=3); a.set_ylim(0, 1); a.set_title(f"{clf} : {m}"); a.tick_params(axis="x", rotation=30)
    fig.suptitle(f"Utilité applicative sur {split} (flux réels) : moyenne ± écart-type, 3 graines"); fig.tight_layout(); fig.savefig(R / f"figures/aval_{split}.png", dpi=140); plt.close(fig)
    z = np.load(R / f"downstream/confusions_{split}.npz"); names = list(z["names"]); fig, ax = plt.subplots(2, 3, figsize=(20, 13))
    for i, clf in enumerate(("RF", "MLP")):
        for j, s in enumerate(("reel", "reel+SMOTE", "reel+B")):
            m = sum(z["cms"][k, 0] for k, n in enumerate(names) if n.startswith(f"{clf}__{s}__")); m = m / m.sum(1, keepdims=True); a = ax[i, j]; a.imshow(m, cmap="Blues", vmin=0, vmax=1); a.set_title(f"{clf} {s}")
            a.set_xticks(range(K), SHORT, rotation=90, fontsize=7); a.set_yticks(range(K), SHORT, fontsize=7)
            for r in range(K):
                for c in range(K):
                    if m[r, c] >= .01: a.text(c, r, f"{m[r, c]:.2f}", ha="center", va="center", fontsize=6, color="w" if m[r, c] > .5 else "k")
    fig.tight_layout(); fig.savefig(R / f"figures/confusions_{split}.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    (R / "figures").mkdir(parents=True, exist_ok=True); examples(); history(["A_final", "B_final", "C_final"]); tables()
    for s in ("monitor", "test"):
        if (R / f"downstream/summary_{s}.csv").exists(): downstream(s)
