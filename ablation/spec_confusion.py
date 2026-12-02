import os
import sys
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import box_recipes
import eval_spec
from config_loader import load_config, setup_logging

APPROACH = sys.argv[1] if len(sys.argv) > 1 else "photo_all"
PRED_JSON = sys.argv[2] if len(sys.argv) > 2 else None
SPLIT = sys.argv[3] if len(sys.argv) > 3 else "val"

log = setup_logging("spec_confusion")

CLASSES = eval_spec.CLASSES
MATCH_R_PX = eval_spec.MATCH_R_PX
MAG_BINS = eval_spec.MAG_BINS
N_BOOT = 1000
SEED = 0
CATEGORIES = ["tp", "blend", "as_quasar", "as_star", "as_galaxy", "low_conf_same", "low_conf_other", "nothing"]


def load_predictions(paths):
    written = defaultdict(set)
    for n in os.listdir(paths[f"{SPLIT}_img_path"]):
        if n.endswith(".tiff"):
            f, ix, iy = eval_spec.tile_index(n[:-5])
            written[f].add((ix, iy))
    origins = box_recipes.tile_origins(eval_spec.IMG_SIZE, box_recipes.TILE_SIZE, box_recipes.TILE_OVERLAP_EVAL)
    cores = eval_spec.core_bounds(origins)
    rows = []
    for p in json.load(open(PRED_JSON)):
        f, ix, iy = eval_spec.tile_index(str(p["image_id"]))
        rows.append((f, ix, iy, origins[ix] + p["bbox"][0] + p["bbox"][2] / 2.0, origins[iy] + p["bbox"][1] + p["bbox"][3] / 2.0,
                     p["category_id"] - 1, p["score"]))
    pr = pd.DataFrame(rows, columns=["field", "ix", "iy", "x", "y", "cls", "score"])
    lo, hi = np.array([c[0] for c in cores]), np.array([c[1] for c in cores])
    ix, iy = pr["ix"].to_numpy(), pr["iy"].to_numpy()
    keep = (pr["x"] >= lo[ix]) & (pr["x"] < hi[ix]) & (pr["y"] >= lo[iy]) & (pr["y"] < hi[iy])
    return pr[keep].reset_index(drop=True), written, cores


def categorise(preds, truth, cuts):
    n = len(truth)
    cat = np.full(n, "nothing", dtype=object)
    rival = np.zeros(n, dtype=bool)
    ceiling = np.zeros(n, dtype=bool)
    if n == 0:
        return cat, rival, ceiling
    pc, ps = preds["cls"].to_numpy(int), preds["score"].to_numpy(float)
    above = ps >= np.array([cuts[c] for c in CLASSES])[pc]
    records, _, _ = eval_spec.match_field(preds[above], truth, np.zeros((0, 2)))
    tcls = truth["cls"].to_numpy(int)
    for c in CLASSES:
        idx = np.flatnonzero(tcls == c)
        for _, tp, j in records[c]:
            if tp:
                cat[idx[j]] = "tp"
    near = cKDTree(preds[["x", "y"]].to_numpy()).query_ball_point(truth[["x", "y"]].to_numpy(), MATCH_R_PX) if len(preds) else [[] for _ in range(n)]
    for i in range(n):
        k = np.asarray(near[i], dtype=int)
        same, other = k[pc[k] == tcls[i]], k[pc[k] != tcls[i]]
        other_up = other[above[other]]
        ceiling[i] = len(same) > 0
        rival[i] = len(other_up) > 0
        if cat[i] == "tp":
            continue
        if above[same].any():
            cat[i] = "blend"
        elif len(other_up):
            cat[i] = "as_" + CLASSES[int(pc[other_up[np.argmax(ps[other_up])]])]
        elif len(same):
            cat[i] = "low_conf_same"
        elif len(other):
            cat[i] = "low_conf_other"
    return cat, rival, ceiling


def main():
    t0 = time.time()
    paths = load_config(f"config/paths_{APPROACH}.json")
    out_dir = os.path.dirname(os.path.abspath(PRED_JSON))
    spec_summary = json.load(open(os.path.join(out_dir, "spec_eval_%s.json" % SPLIT)))
    cuts = {c: spec_summary[name]["conf_at_best_f1"] for c, name in CLASSES.items()}
    pr, written, cores = load_predictions(paths)
    log.info("start approach=%s split=%s predictions=%d kept from %s, cutoffs %s, match radius %.1f px",
             APPROACH, SPLIT, len(pr), PRED_JSON, {CLASSES[c]: round(v, 4) for c, v in cuts.items()}, MATCH_R_PX)
    frames = []
    for f in sorted(set(pr["field"]) & set(written)):
        truth, _ = eval_spec.field_truth_and_ignore(paths, f, written[f], cores)
        cat, rival, ceiling = categorise(pr[pr["field"] == f], truth, cuts)
        frames.append(pd.DataFrame({"field": f, "cls": truth["cls"].to_numpy(int), "mag": truth["mag"].to_numpy(float),
                                    "cat": cat, "rival": rival, "ceiling": ceiling}))
    allt = pd.concat(frames, ignore_index=True)
    fields = sorted(allt["field"].unique())
    rng = np.random.default_rng(SEED)
    result = {"cutoffs": {CLASSES[c]: cuts[c] for c in CLASSES}, "match_radius_px": MATCH_R_PX, "fields": len(fields)}
    for c, name in CLASSES.items():
        t = allt[allt["cls"] == c]
        counts = t["cat"].value_counts().reindex(CATEGORIES, fill_value=0)
        tp_f = t.assign(tp=t["cat"] == "tp").groupby("field")["tp"].sum().reindex(fields, fill_value=0).to_numpy()
        n_f = t.groupby("field").size().reindex(fields, fill_value=0).to_numpy()
        boot = []
        for _ in range(N_BOOT):
            s = rng.integers(0, len(fields), len(fields))
            boot.append(tp_f[s].sum() / max(n_f[s].sum(), 1))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        bins = pd.cut(t["mag"], MAG_BINS, right=False)
        by_mag = {"%.1f-%.1f" % (b.left, b.right): {k: int(v) for k, v in t[bins == b]["cat"].value_counts().reindex(CATEGORIES, fill_value=0).items()}
                  for b in bins.cat.categories}
        result[name] = {"n": int(len(t)), "tp": int(counts["tp"]), "recall": float(counts["tp"] / max(len(t), 1)),
                        "recall_ci95": [float(lo), float(hi)], "recall_any_conf": float(t["ceiling"].mean()),
                        "tp_with_rival_call": int(((t["cat"] == "tp") & t["rival"]).sum()),
                        "fn": {k: int(counts[k]) for k in CATEGORIES if k != "tp"}, "by_mag": by_mag}
        log.info("%-6s n %d | TP %d recall %.3f [95%% CI %.3f-%.3f] (eval_spec %.3f) | any-confidence recall %.3f | FN %s | TP also called another class %d",
                 name, len(t), counts["tp"], result[name]["recall"], lo, hi, spec_summary[name]["recall_at_best_f1"],
                 result[name]["recall_any_conf"], result[name]["fn"], result[name]["tp_with_rival_call"])
    out = os.path.join(out_dir, "spec_confusion_%s.json" % SPLIT)
    with open(out + ".part", "w") as fh:
        json.dump(result, fh, indent=1)
    os.replace(out + ".part", out)
    log.info("written %s | %.0fs", out, time.time() - t0)


if __name__ == "__main__":
    main()
