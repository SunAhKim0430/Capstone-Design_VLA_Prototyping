"""Position probe, step 3: can the displacement of the target object be read linearly from the features?

Frames: first observation of scenes in which only the target object was moved (robot in its start pose).
Target of the probe: the (x, y) displacement of the object from its unshifted position (0 for unshifted frames).
Ridge regression on standardised features, 5-fold split by (task, initial state); R^2 pooled over tasks and the
mean of per-task R^2. Also an open-loop counterpart of the target shift: how much the predicted first action chunk moves with
the object (slope of the summed predicted x/y translation of the chunk against the displacement).

    python -m scripts.probe.probe --frames <frames_dir> --features <features_dir> --out <out_dir> --models frozen_s42,first7_s42 \
        --suites libero_object --layers 4,8,12,16,20,24,28
The paper reports R^2 of the embodied-action-token features (`emb_L<layer>`).
"""
import argparse
import json
import pathlib
import warnings

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ALPHAS = [1e1, 1e2, 1e3, 1e4, 1e5]


def cv_predict(X, y, groups):
    p = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        p[te] = RidgeCV(alphas=ALPHAS).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="A,r2,B")
    ap.add_argument("--suites", default="libero_object,libero_spatial")
    ap.add_argument("--layers", default="4,8,12,16,20,24,28")
    args = ap.parse_args()
    models = args.models.split(",")
    layers = [int(x) for x in args.layers.split(",")]
    res = {}
    for suite in args.suites.split(","):
        f = pathlib.Path(args.frames) / f"{suite}.npz"
        if not f.exists():
            continue
        D = np.load(f)
        y = D["delta"].astype(np.float64)
        task = D["task_id"]
        groups = task * 1000 + D["init"]
        print(f"{suite}: {len(y)} frames ({int(D['shifted'].sum())} shifted), displacement std {100 * y.std():.1f} cm", flush=True)

        def run(name, X):
            p = cv_predict(X.astype(np.float32), y, groups)
            per_task = [r2_score(y[task == t], p[task == t]) for t in np.unique(task)]
            res[f"{suite}|{name}"] = dict(r2=float(r2_score(y, p)), r2_per_task_mean=float(np.mean(per_task)),
                                          rmse_cm=float(100 * np.sqrt(((p - y) ** 2).sum(1).mean())))
            print(f"  {name:12s} R2 {res[f'{suite}|{name}']['r2']:.3f}  per-task mean R2 {np.mean(per_task):.3f}  "
                  f"RMSE {res[f'{suite}|{name}']['rmse_cm']:.2f} cm", flush=True)

        F = {m: np.load(pathlib.Path(args.features) / m / f"{suite}_shifted_feat.npz") for m in models
             if (pathlib.Path(args.features) / m / f"{suite}_shifted_feat.npz").exists()}
        first = next(iter(F.values()))
        run("vision", first["img_L0"])
        for m, feat in F.items():
            for l in layers:
                run(f"{m}/emb_L{l}", feat[f"emb_L{l}"])
            run(f"{m}/img_L28", feat["img_L28"])
            # open-loop counterpart of the target shift: does the predicted motion change with the object position?
            # summed normalised x / y translation of the 7-step chunk, regressed on the displacement per task
            mv = feat["pred"][:, :, :2].sum(axis=1).astype(np.float64)
            slopes, r2s = [], []
            for t in np.unique(task):
                k = task == t
                A = np.c_[y[k], np.ones(k.sum())]
                coef, *_ = np.linalg.lstsq(A, mv[k], rcond=None)
                r2s.append(r2_score(mv[k], A @ coef))
                slopes.append(float(np.linalg.norm(coef[:2])))
            res[f"{suite}|{m}/pred_motion"] = dict(r2_per_task_mean=float(np.mean(r2s)), slope_norm_mean=float(np.mean(slopes)))
            print(f"  {m}/pred_motion: per-task R2 of (chunk x/y motion ~ displacement) {np.mean(r2s):.3f}, "
                  f"mean slope norm {np.mean(slopes):.2f} (normalised action units per m)", flush=True)
        res[f"{suite}|info"] = dict(n=int(len(y)), n_shifted=int(D["shifted"].sum()), disp_std_cm=float(100 * y.std()))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "shifted_probe_results.json").write_text(json.dumps(res, indent=1))
    print("PROBE_DONE")


if __name__ == "__main__":
    main()
