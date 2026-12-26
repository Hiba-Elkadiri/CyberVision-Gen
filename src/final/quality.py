"""Qualité des synthèses contre train_monitor. python -m src.final.quality TAG|SMOTE|REEL ..."""
from __future__ import annotations
import json, sys, warnings
import numpy as np, pandas as pd, torch
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.neighbors import NearestNeighbors
from src.final.data import *
from src.final.models import Representation, residuals, typed, TRIPLETS, D, K
from src.final.synth import *
from src.evaluation.constraint_validator_v2 import validate_frame_v2
warnings.filterwarnings("ignore"); torch.set_num_threads(1); N = 300


def corr(z, y): 
    return [np.nan_to_num(np.corrcoef(z.T))] + [np.nan_to_num(np.corrcoef(z[y == c].T)) for c in range(K)]


def main(tag):
    out = ROOT / "results/final/quality"; out.mkdir(parents=True, exist_ok=True)
    mx, my = capped("monitor", N); fx, fy = capped("fit", 5000, 43); rep = Representation().fit(fx); per = {c: N for c in range(K)}
    if tag == "REEL": raw, sy = capped("fit", N, 99); raw = raw.astype(float)
    elif tag == "SMOTE": raw, sy = smote_rows(fx, fy, per, 5)
    else: raw, sy = gan_rows(tag, per, 2026)
    s = typed(raw); zm, zs, zf = (rep.encode(v).numpy() for v in (mx, s, fx)); res = {"source": tag, "n": len(s)}
    am, as_ = np.arcsinh(mx.astype(float)), np.arcsinh(s); sd = am.std(0).clip(1e-3)
    ks = np.array([[ks_2samp(mx[my == c][:, j], s[sy == c][:, j].astype(np.float32), method="asymp").statistic for j in range(D)] for c in range(K)])
    wd = np.array([[wasserstein_distance(am[my == c][:, j], as_[sy == c][:, j]) / sd[j] for j in range(D)] for c in range(K)])
    pd.DataFrame(ks, index=SHORT, columns=FEATURES).to_csv(out / f"ks_{tag}.csv")
    res |= {"KS": ks.mean(), "KS_rares": ks[RARE].mean(), "Wasserstein_norm": wd.mean()}
    cm, cs = corr(zm, my), corr(zs, sy); d = [np.abs(a - b).mean() for a, b in zip(cm, cs)]
    res |= {"ecart_corr_global": d[0], "ecart_corr_intra_classe": np.mean(d[1:])}
    inv = lambda v: validate_frame_v2(pd.DataFrame(v, columns=FEATURES), SCHEMA)
    v = inv(s); res |= {"invalides_brut_%": 100 * inv(raw).invalid_rate, "invalides_type_%": 100 * v.invalid_rate, "invalides_projete_%": 100 * inv(project(raw)).invalid_rate}
    r = v.records[(v.records.group == "__all__") & v.records.hard_constraint]; res["violations_par_famille"] = {k: int(q) for k, q in r.groupby("rule_type").violation_count.sum().items() if q}
    rel = lambda a, b: (a - b) > .01 * np.maximum(np.abs(b), 1)
    res["ordre_viole_>1%_%"] = 100 * np.mean(np.any([rel(s[:, i], s[:, j]) | rel(s[:, j], s[:, k]) for i, j, k in TRIPLETS], 0))
    e = {k: q.abs().numpy() for k, q in residuals(torch.tensor(as_)).items()}
    res |= {"totaux_ecart_median": np.mean([np.median(q) for q in e.values()]), "totaux_>5%_%": 100 * np.mean([np.mean(q > .05) for q in e.values()])}
    p = project(raw); res["cellules_modifiees_projection_%"] = 100 * np.mean(np.abs(np.arcsinh(p) - as_) > .05)
    h = row_hash(s); res |= {"doublons_train_%": 100 * np.isin(h, row_hash(load("fit")[0])).mean(), "doublons_internes_%": 100 * (1 - len(np.unique(h)) / len(h))}
    dcr, dcm, cov, pre = [], [], [], []
    for c in range(K):
        F, S, M = zf[fy == c], zs[sy == c], zm[my == c]; nn = NearestNeighbors(n_neighbors=1).fit(F)
        dcr.append(np.median(nn.kneighbors(S)[0])); dcm.append(np.median(nn.kneighbors(M)[0])); k = min(5, len(M) - 1)
        rad = NearestNeighbors(n_neighbors=k + 1).fit(M).kneighbors(M)[0][:, -1]; dist = np.linalg.norm(M[:, None] - S[None], axis=2) if len(M) * len(S) < 1e5 else None
        cov.append(np.mean(dist.min(1) <= rad + 1e-6)); pre.append(np.mean((dist <= rad[:, None] + 1e-6).any(0)))
    res |= {"DCR_median": np.mean(dcr), "DCR_reel_monitor": np.mean(dcm), "couverture_diversite": np.mean(cov), "precision_varietes": np.mean(pre)}
    res["par_classe"] = {n: {"KS": ks[c].mean(), "couverture": cov[c], "precision": pre[c], "invalides_%": 100 * v.row_invalid[sy == c].mean()} for c, n in enumerate(SHORT)}
    (out / f"quality_{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print({k: (round(float(q), 4) if not isinstance(q, (str, dict)) else q) for k, q in res.items() if k != "par_classe"})


if __name__ == "__main__":
    for t in sys.argv[1:]: main(t)
