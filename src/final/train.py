"""python -m src.final.train --variant A|B|C [--arch mlp|cnn] [--rep quantile|log] --iters N --tag NOM"""
from __future__ import annotations
import argparse, copy, time, warnings
import numpy as np, pandas as pd, torch
from scipy.stats import ks_2samp
from src.final.data import ROOT, CLASSES, FIT_COUNTS, RARE, SCHEMA, FEATURES, capped
from src.final.models import *
from src.evaluation.constraint_validator_v2 import validate_frame_v2

warnings.filterwarnings("ignore", message="ks_2samp")
W = {"non_negativite": 1., "entiers": .5, "min_moy_max": 5., "drapeaux": 1., "totaux": 5.}


def monitor(gen, rep, mx, my):
    s = typed(sample(gen, rep, my, 777)); a = torch.tensor(np.arcsinh(s))
    ks = [np.mean([ks_2samp(mx[my == c][:, j], s[my == c][:, j]).statistic for j in range(D)]) for c in range(K)]
    return {"ks": float(np.mean(ks)), "ks_rares": float(np.mean([ks[c] for c in RARE])),
            "invalides_strict": validate_frame_v2(pd.DataFrame(s, columns=FEATURES), SCHEMA).invalid_rate,
            "erreur_totaux": float(np.mean([r.abs().median() for r in residuals(a).values()])),
            **{"pen_" + k: float(v) for k, v in penalties(a).items()}}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--variant", choices="ABC", required=True); p.add_argument("--arch", default="mlp")
    p.add_argument("--rep", default="quantile"); p.add_argument("--iters", type=int, default=6000); p.add_argument("--tag", required=True)
    p.add_argument("--n_critic", type=int, default=3); p.add_argument("--batch", type=int, default=256); p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=7001); p.add_argument("--threads", type=int, default=1); p.add_argument("--every", type=int, default=500)
    p.add_argument("--pw", type=float, default=1., help="échelle des pénalités de B")
    p.add_argument("--width", type=int, default=16, help="canaux du CNN")
    o = p.parse_args(); weights = {k: v * o.pw for k, v in W.items()}; out = ROOT / "models/final" / f"{o.tag}.pt"; hist = ROOT / "results/final/history" / f"{o.tag}.csv"
    if out.exists() or hist.exists(): raise FileExistsError(o.tag)
    out.parent.mkdir(parents=True, exist_ok=True); hist.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(o.threads); torch.manual_seed(o.seed); rng = np.random.default_rng(o.seed)
    x, y = capped("fit", 20000); rep = Representation(o.rep)
    b, by = capped("fit", 5000, 43); rep.fit(b); z = rep.encode(x)
    mx, my = capped("monitor", 300); pools = [np.flatnonzero(y == c) for c in range(K)]
    G = CNNGenerator(c=o.width) if o.arch == "cnn" else MLPGenerator(deep_cond=o.variant == "C"); C = CNNCritic(c=o.width) if o.arch == "cnn" else MLPCritic()
    E = copy.deepcopy(G).eval(); og = torch.optim.Adam(G.parameters(), o.lr, (0., .9)); oc = torch.optim.Adam(C.parameters(), o.lr, (0., .9))
    # A et B : classes uniformes. C : sur-échantillonnage des rares + conditionnement à chaque couche + classifieur auxiliaire.
    pr = FIT_COUNTS ** (-.25 if o.variant == "C" else 0.); pr = pr / pr.sum(); aux = None
    if o.variant == "C":
        aux = nn.Sequential(nn.Linear(D, 128), nn.LeakyReLU(.2), nn.Linear(128, K)); oa = torch.optim.Adam(aux.parameters(), 1e-3)
    ce = nn.functional.cross_entropy; log = []; t0 = time.time()
    def batch():
        l = rng.choice(K, o.batch, p=pr); i = np.array([pools[c][rng.integers(len(pools[c]))] for c in l]); return z[i], torch.as_tensor(l)
    for it in range(1, o.iters + 1):
        for gr in (og, oc):
            for q in gr.param_groups: q["lr"] = o.lr * min(1., 2 * (1 - (it - 1) / o.iters) + .05)
        for _ in range(o.n_critic):
            r, l = batch(); f = G(torch.randn(o.batch, G.z), l).detach(); e = torch.rand(o.batch, 1)
            h = (e * r + (1 - e) * f).requires_grad_(True); gr = torch.autograd.grad(C(h, l).sum(), h, create_graph=True)[0]
            gp = ((gr.norm(2, 1) - 1) ** 2).mean(); w = C(r, l).mean() - C(f, l).mean(); lc = -w + 10 * gp
            oc.zero_grad(); lc.backward(); oc.step()
        if aux is not None:
            la = ce(aux(r + .05 * torch.randn_like(r)), l); oa.zero_grad(); la.backward(); oa.step()
        _, l = batch(); f = G(torch.randn(o.batch, G.z), l); lg = -C(f, l).mean()
        if o.variant == "B":
            pen = penalties(rep.decode_asinh(f)); lg = lg + min(1., it / (.2 * o.iters)) * sum(weights[k] * v for k, v in pen.items())
        if aux is not None: lg = lg + .2 * ce(aux(f), l)
        og.zero_grad(); lg.backward(); og.step()
        if not torch.isfinite(lg): raise FloatingPointError(f"perte non finie à {it}")
        with torch.no_grad():
            for a_, b_ in zip(E.parameters(), G.parameters()): a_.lerp_(b_, .002 if it > 500 else .05)
        if it % o.every == 0 or it == o.iters:
            log.append({"iter": it, "wasserstein": float(w), "gp": float(gp), "loss_g": float(lg), "sec": time.time() - t0, **monitor(E, rep, mx, my)})
            pd.DataFrame(log).to_csv(hist, index=False); print({k: round(v, 4) for k, v in log[-1].items()}, flush=True)
    torch.save({"config": vars(o), "penalty_weights": weights if o.variant == "B" else None, "class_probs": pr.tolist(), "generator_ema": E.state_dict(),
                "generator": G.state_dict(), "critic": C.state_dict(), "representation": rep.state_dict(), "features": FEATURES, "classes": CLASSES}, out)


def load_model(tag):
    s = torch.load(ROOT / "models/final" / f"{tag}.pt", weights_only=True); c = s["config"]
    g = CNNGenerator(c=c.get("width", 48)) if c["arch"] == "cnn" else MLPGenerator(deep_cond=c["variant"] == "C"); g.load_state_dict(s["generator_ema"])
    r = Representation(c["rep"]); r.load_state_dict(s["representation"]); return g.eval(), r


if __name__ == "__main__":
    main()
