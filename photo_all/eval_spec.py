import os
import sys
import json
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

import box_recipes
from config_loader import load_config, setup_logging

APPROACH = sys.argv[1] if len(sys.argv) > 1 else "photo_all"
PRED_JSON = sys.argv[2] if len(sys.argv) > 2 else None
SPLIT = sys.argv[3] if len(sys.argv) > 3 else "val"

log = setup_logging("eval_spec")
warnings.filterwarnings("ignore", module="astropy")

MATCH_R_PX = 3.0
S2N_MIN_LABEL = 3.0
IMG_SIZE = 9088
OFFSET = (11000 - IMG_SIZE) // 2
N_BOOT = 1000
SEED = 0
MAG_BINS = [0.0, 18.0, 19.0, 20.0, 21.0, box_recipes.MAG_FAINT]
CLASSES = {0: "quasar", 1: "star", 2: "galaxy"}


def tile_index(stem):
    field, ix, iy = stem[:13], stem[14:].split("-")[0], stem[14:].split("-")[1]
    return field, int(ix), int(iy)


def core_bounds(origins):
    return [(o, origins[i + 1] if i + 1 < len(origins) else IMG_SIZE) for i, o in enumerate(origins)]


def in_written_core(x, y, written, cores):
    out = np.zeros(len(x), dtype=bool)
    for ix, (x0, x1) in enumerate(cores):
        mx = (x >= x0) & (x < x1)
        if not mx.any():
            continue
        for iy, (y0, y1) in enumerate(cores):
            if (ix, iy) in written:
                out |= mx & (y >= y0) & (y < y1)
    return out


def field_truth_and_ignore(paths, field, written, cores):
    w = WCS(fits.getheader(os.path.join(paths["image_path"], "%s_%s.fits.fz" % (field, box_recipes.BAND_FILES["r"])), 1))
    spec = box_recipes.load_spec_catalog(paths["catalog_path"], field)
    mag = spec["mag_auto_r"].to_numpy(float)
    s2n = spec["s2n_auto_det"].to_numpy(float)
    spec = spec[np.isfinite(mag) & (mag < box_recipes.MAG_FAINT) & (s2n >= S2N_MIN_LABEL)].reset_index(drop=True)
    sx, sy = w.all_world2pix(spec["ra"].to_numpy(float), spec["dec"].to_numpy(float), 0)
    sx, sy = sx - OFFSET, sy - OFFSET
    keep = in_written_core(sx, sy, written, cores)
    truth = pd.DataFrame({"x": sx[keep], "y": sy[keep], "cls": spec["class"].to_numpy(int)[keep],
                          "mag": spec["mag_auto_r"].to_numpy(float)[keep], "id": spec["id"].to_numpy()[keep]})
    photo = pd.read_parquet(os.path.join(paths["photo_catalog_path"], "%s.parquet" % field), columns=["id", "ra", "dec"])
    photo = photo[~photo["id"].isin(set(truth["id"]))]
    px, py = w.all_world2pix(photo["ra"].to_numpy(float), photo["dec"].to_numpy(float), 0)
    ignore = np.column_stack([px - OFFSET, py - OFFSET])
    return truth, ignore


def match_field(preds, truth, ignore):
    records = {c: [] for c in CLASSES}
    ign_tree = cKDTree(ignore) if len(ignore) else None
    mags = {}
    for c in CLASSES:
        t = truth[truth["cls"] == c]
        mags[c] = t["mag"].to_numpy()
        p = preds[preds["cls"] == c].sort_values("score", ascending=False)
        if len(p) == 0:
            continue
        xy = p[["x", "y"]].to_numpy()
        sc = p["score"].to_numpy()
        ign = ign_tree.query_ball_point(xy, MATCH_R_PX, return_length=True) > 0 if ign_tree is not None else np.zeros(len(p), bool)
        txy = t[["x", "y"]].to_numpy()
        near = cKDTree(txy).query_ball_point(xy, MATCH_R_PX) if len(t) else [[] for _ in range(len(p))]
        has_near = np.array([len(n) > 0 for n in near], dtype=bool)
        records[c] += [(s, 0, -1) for s in sc[~has_near & ~ign]]
        used = np.zeros(len(t), dtype=bool)
        for k in np.flatnonzero(has_near):
            free = [j for j in near[k] if not used[j]]
            if free:
                d = np.hypot(txy[free, 0] - xy[k, 0], txy[free, 1] - xy[k, 1])
                j = free[int(np.argmin(d))]
                used[j] = True
                records[c].append((sc[k], 1, j))
            else:
                records[c].append((sc[k], 0, -1))
    return records, {c: int((truth["cls"] == c).sum()) for c in CLASSES}, mags


def average_precision(scores, tps, n_truth):
    if n_truth == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(tps)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_truth
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, grid, side="left")
    return float(np.mean(np.where(idx < len(envelope), envelope[np.minimum(idx, len(envelope) - 1)], 0.0)))


def pooled_ap(per_field, fields, c):
    scores, tps, n = [], [], 0
    for f in fields:
        rec, nt = per_field[f]["records"][c], per_field[f]["n_truth"][c]
        scores += [r[0] for r in rec]
        tps += [r[1] for r in rec]
        n += nt
    return average_precision(scores, tps, n), n


def main():
    t0 = time.time()
    paths = load_config(f"config/paths_{APPROACH}.json")
    img_dir = paths[f"{SPLIT}_img_path"]
    preds = json.load(open(PRED_JSON))
    log.info("start approach=%s split=%s predictions=%d from %s, match radius %.1f px", APPROACH, SPLIT, len(preds), PRED_JSON, MATCH_R_PX)
    written = defaultdict(set)
    for n in os.listdir(img_dir):
        if n.endswith(".tiff"):
            f, ix, iy = tile_index(n[:-5])
            written[f].add((ix, iy))
    origins = box_recipes.tile_origins(IMG_SIZE, box_recipes.TILE_SIZE, box_recipes.TILE_OVERLAP_EVAL)
    cores = core_bounds(origins)
    rows = []
    for p in preds:
        f, ix, iy = tile_index(str(p["image_id"]))
        x = origins[ix] + p["bbox"][0] + p["bbox"][2] / 2.0
        y = origins[iy] + p["bbox"][1] + p["bbox"][3] / 2.0
        rows.append((f, ix, iy, x, y, p["category_id"] - 1, p["score"]))
    pr = pd.DataFrame(rows, columns=["field", "ix", "iy", "x", "y", "cls", "score"])
    cx = np.array([cores[i][0] for i in pr["ix"]]), np.array([cores[i][1] for i in pr["ix"]])
    cy = np.array([cores[i][0] for i in pr["iy"]]), np.array([cores[i][1] for i in pr["iy"]])
    pr = pr[(pr["x"] >= cx[0]) & (pr["x"] < cx[1]) & (pr["y"] >= cy[0]) & (pr["y"] < cy[1])]
    scored = sorted(set(pr["field"]) & set(written))
    log.info("%d tiles in %d %s fields; %d fields have predictions and are scored; %d predictions kept after assigning each pixel to one tile",
             sum(len(v) for v in written.values()), len(written), SPLIT, len(scored), len(pr))
    per_field = {}
    for i, f in enumerate(scored, 1):
        truth, ignore = field_truth_and_ignore(paths, f, written[f], cores)
        rec, nt, mags = match_field(pr[pr["field"] == f], truth, ignore)
        per_field[f] = {"records": rec, "n_truth": nt, "mags": mags}
        log.info("field %d/%d %s: spectroscopic truth q/s/g %s, ignore sources %d", i, len(scored), f, [nt[c] for c in CLASSES], len(ignore))
    fields = sorted(per_field)
    rng = np.random.default_rng(SEED)
    summary = {}
    for c, name in CLASSES.items():
        ap, n = pooled_ap(per_field, fields, c)
        boot = [pooled_ap(per_field, list(rng.choice(fields, len(fields))), c)[0] for _ in range(N_BOOT)]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        scores = np.concatenate([[r[0] for r in per_field[f]["records"][c]] for f in fields])
        tps = np.concatenate([[r[1] for r in per_field[f]["records"][c]] for f in fields])
        order = np.argsort(-scores, kind="stable")
        ctp = np.cumsum(tps[order])
        prec = ctp / np.arange(1, len(order) + 1)
        rec = ctp / max(n, 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        k = int(np.argmax(f1)) if len(f1) else 0
        thr = float(scores[order][k]) if len(f1) else float("nan")
        hit_mags = np.concatenate([per_field[f]["mags"][c][[r[2] for r in per_field[f]["records"][c] if r[1] and r[0] >= thr]] for f in fields])
        all_mags = np.concatenate([per_field[f]["mags"][c] for f in fields])
        h_all = np.histogram(all_mags, MAG_BINS)[0]
        h_hit = np.histogram(hit_mags, MAG_BINS)[0]
        summary[name] = {"ap": ap, "ap_ci95": [float(lo), float(hi)], "n_truth": n, "best_f1": float(f1[k]) if len(f1) else float("nan"),
                         "conf_at_best_f1": thr, "precision_at_best_f1": float(prec[k]) if len(f1) else float("nan"),
                         "recall_at_best_f1": float(rec[k]) if len(f1) else float("nan"),
                         "recall_by_mag": {"%.1f-%.1f" % (MAG_BINS[i], MAG_BINS[i + 1]): [int(h_hit[i]), int(h_all[i])] for i in range(len(h_all))}}
        log.info("%-6s AP %.3f [95%% CI %.3f-%.3f, %d fields bootstrapped] truth %d | best F1 %.3f at conf %.3f: precision %.3f recall %.3f | recall by r mag %s",
                 name, ap, lo, hi, len(fields), n, summary[name]["best_f1"], thr, summary[name]["precision_at_best_f1"], summary[name]["recall_at_best_f1"],
                 "  ".join("%s: %d/%d" % (k2, v[0], v[1]) for k2, v in summary[name]["recall_by_mag"].items()))
    mean_ap = float(np.nanmean([summary[n]["ap"] for n in CLASSES.values()]))
    summary["mean_ap"] = mean_ap
    out = os.path.join(os.path.dirname(os.path.abspath(PRED_JSON)), "spec_eval_%s.json" % SPLIT)
    with open(out + ".part", "w") as fh:
        json.dump(summary, fh, indent=1)
    os.replace(out + ".part", out)
    log.info("mean AP over classes %.3f | written %s | %.0fs", mean_ap, out, time.time() - t0)


if __name__ == "__main__":
    main()
