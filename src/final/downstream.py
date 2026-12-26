"""Utilité applicative. Étapes : fit SEED (train_fit seul) | score monitor | freeze | score test (une seule fois).

Même réel plafonné, même quantité ajoutée (classes rares portées à TARGET), mêmes classifieurs pour tous les scénarios.
"""
from __future__ import annotations
import hashlib, json, sys, time, warnings
import joblib, numpy as np, pandas as pd, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier
from src.final.data import *
from src.final.models import Representation, typed, K
from src.final.synth import smote_rows, gan_rows, project, row_hash
warnings.filterwarnings("ignore")
CAP, TARGET = 20000, 5000; SEEDS = (1, 2, 3); OUT = ROOT / "results/final/downstream"; MOD = ROOT / "models/final/classifiers"
CFG = json.loads((ROOT / "configs/final_downstream.json").read_text(encoding="utf-8")) if (ROOT / "configs/final_downstream.json").exists() else {}
MODELS = CFG.get("models", {})  # {"A": tag, "B": tag, "C": tag, ...}


def fit(seed):
    torch.set_num_threads(1); MOD.mkdir(parents=True, exist_ok=True); x, y = capped("fit", CAP, 42 + seed); need = {c: TARGET - int((y == c).sum()) for c in range(K)}
    need = {c: n for c, n in need.items() if n > 0}; rep = Representation().fit(capped("fit", 5000, 43)[0]); sc = {"reel": None, "reel+SMOTE": smote_rows(x, y, need, seed)}
    for n, tag in MODELS.items(): sc["reel+" + n] = gan_rows(tag, need, 100 + seed)
    for n in CFG.get("projected", []): r, l = sc["reel+" + n]; sc[f"reel+{n}proj"] = (project(r), l)
    for name, a in sc.items():
        X, Y = (x, y) if a is None else (np.concatenate((x, typed(a[0]).astype(np.float32))), np.concatenate((y, a[1])))
        p = np.random.default_rng(seed).permutation(len(Y)); X, Y = X[p], Y[p]
        for clf in ("RF", "MLP"):
            f = MOD / f"{clf}__{name}__s{seed}.joblib"
            if f.exists(): raise FileExistsError(f)
            t = time.time()
            if clf == "RF": m = RandomForestClassifier(100, max_depth=20, min_samples_leaf=2, max_features="sqrt", n_jobs=2, random_state=seed).fit(X, Y)
            else: m = MLPClassifier((128, 64), batch_size=512, max_iter=12, random_state=seed).fit(rep.encode(X).numpy(), Y)
            joblib.dump(m, f, compress=3); print(f.name, len(Y), round(time.time() - t, 1), flush=True)


def metrics(cm):
    tp = np.diag(cm).astype(float); r = tp / np.maximum(cm.sum(1), 1); p = tp / np.maximum(cm.sum(0), 1); return p, r, 2 * p * r / np.maximum(p + r, 1e-12)


def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()


def freeze():
    if FREEZE.exists(): raise FileExistsError(FREEZE)
    files = sorted(MOD.glob("*.joblib")) + [ROOT / "models/final" / f"{t}.pt" for t in MODELS.values()] + [ROOT / "configs/final_downstream.json", ROOT / "src/final/downstream.py"]
    FREEZE.write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "cap": CAP, "target": TARGET, "seeds": SEEDS, "sha256": {str(f.relative_to(ROOT)): digest(f) for f in files}}, indent=1), encoding="utf-8"); print("gel :", len(files), "fichiers")


def score(split):
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / f"summary_{split}.csv").exists(): raise FileExistsError(f"{split} déjà évalué")
    if split == "test":
        bad = [f for f, h in json.loads(FREEZE.read_text(encoding="utf-8"))["sha256"].items() if digest(ROOT / f) != h]
        if bad: raise RuntimeError(f"Artefacts modifiés après gel : {bad}")
    x, y = load(split); y = y.astype(int); rep = Representation().fit(capped("fit", 5000, 43)[0])
    ref = load("fit")[0]; h = row_hash(ref)
    if split == "test": h = np.concatenate((h, row_hash(load("monitor")[0])))
    dup = np.isin(row_hash(x), h); print("lignes présentes à l'identique dans le train :", int(dup.sum()), "/", len(y))
    files = sorted(MOD.glob("*.joblib")); ms = [joblib.load(f) for f in files]; cms = np.zeros((len(files), 2, K, K), np.int64)
    for m in ms:
        if hasattr(m, "n_jobs"): m.set_params(n_jobs=4)
    for i in range(0, len(y), 100000):
        b = np.array(x[i:i + 100000]); z = rep.encode(b).numpy(); t = y[i:i + 100000]; u = ~dup[i:i + 100000]
        for k, m in enumerate(ms):
            q = m.predict(b if isinstance(m, RandomForestClassifier) else z)
            cms[k, 0] += confusion_matrix(t, q, labels=range(K)); cms[k, 1] += confusion_matrix(t[u], q[u], labels=range(K))
    S, P = [], []
    for k, f in enumerate(files):
        clf, sc, s = f.stem.split("__"); p, r, f1 = metrics(cms[k, 0]); f1u = metrics(cms[k, 1])[2]
        S.append({"clf": clf, "scenario": sc, "seed": s, "accuracy": np.trace(cms[k, 0]) / len(y), "precision_macro": p.mean(), "rappel_macro": r.mean(), "F1_macro": f1.mean(),
                  "rappel_rares": r[RARE].mean(), "precision_rares": p[RARE].mean(), "F1_rares": f1[RARE].mean(), "F1_macro_sans_doublons_train": f1u.mean()})
        P += [{"clf": clf, "scenario": sc, "seed": s, "classe": SHORT[c], "precision": p[c], "rappel": r[c], "F1": f1[c], "support": int(cms[k, 0][c].sum())} for c in range(K)]
    np.savez_compressed(OUT / f"confusions_{split}.npz", cms=cms, names=[f.stem for f in files], classes=SHORT)
    pd.DataFrame(P).to_csv(OUT / f"per_class_{split}.csv", index=False); S = pd.DataFrame(S); S.to_csv(OUT / f"summary_{split}.csv", index=False)
    print(S.drop(columns="seed").groupby(["clf", "scenario"]).agg(["mean", "std"]).round(4)[["F1_macro", "rappel_rares", "precision_rares", "F1_macro_sans_doublons_train"]].to_string())


if __name__ == "__main__":
    a = sys.argv[1]; fit(int(sys.argv[2])) if a == "fit" else freeze() if a == "freeze" else score(sys.argv[2])
