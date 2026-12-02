import os
import sys
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

import box_recipes
import eval_spec
from config_loader import load_config, setup_logging

APPROACH = sys.argv[1] if len(sys.argv) > 1 else "photo_all"
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "val"
FIELDS = None if len(sys.argv) <= 3 or sys.argv[3] == "all" else set(sys.argv[3].split(","))
OUT_PATH = sys.argv[4] if len(sys.argv) > 4 else None
MODELS = [a.split("=", 1) for a in sys.argv[5:]]

log = setup_logging("eval_spec_iou")

CLASSES = eval_spec.CLASSES
IOU_THRS = np.round(np.linspace(0.5, 0.95, 10), 2)
MATCH_R_PX = eval_spec.MATCH_R_PX
TILE = box_recipes.TILE_SIZE
N_BOOT = 200
SEED = 0


def load_predictions(path, origins, cores):
    rows = []
    for p in json.load(open(path)):
        f, ix, iy = eval_spec.tile_index(str(p["image_id"]))
        if FIELDS is not None and f not in FIELDS:
            continue
        bx, by, bw, bh = p["bbox"]
        x0, y0 = origins[ix] + bx, origins[iy] + by
        rows.append((f, ix, iy, x0, y0, x0 + bw, y0 + bh, p["category_id"] - 1, p["score"]))
    pr = pd.DataFrame(rows, columns=["field", "ix", "iy", "x0", "y0", "x1", "y1", "cls", "score"])
    pr["x"], pr["y"] = (pr["x0"] + pr["x1"]) / 2.0, (pr["y0"] + pr["y1"]) / 2.0
    lo, hi = np.array([c[0] for c in cores]), np.array([c[1] for c in cores])
    ix, iy = pr["ix"].to_numpy(), pr["iy"].to_numpy()
    keep = (pr["x"] >= lo[ix]) & (pr["x"] < hi[ix]) & (pr["y"] >= lo[iy]) & (pr["y"] < hi[iy])
    return pr[keep].reset_index(drop=True)


def box_truth(paths, field, written, cores, origins):
    w = WCS(fits.getheader(os.path.join(paths["image_path"], "%s_%s.fits.fz" % (field, box_recipes.BAND_FILES["r"])), 1))
    lab = box_recipes.load_labels(paths, field, "photo_all", box_recipes.wcs_pixel_scale(w))
    lab = lab[(lab["class_source"] == "spec") & (lab["s2n"] >= eval_spec.S2N_MIN_LABEL)].reset_index(drop=True)
    px, py = w.all_world2pix(lab["ra"].to_numpy(float), lab["dec"].to_numpy(float), 0)
    x, y = np.round(px) - eval_spec.OFFSET, np.round(py) - eval_spec.OFFSET
    keep = eval_spec.in_written_core(x, y, written, cores)
    starts = np.array([c[0] for c in cores])
    x, y, lab = x[keep], y[keep], lab[keep].reset_index(drop=True)
    ix, iy = np.searchsorted(starts, x, side="right") - 1, np.searchsorted(starts, y, side="right") - 1
    ox, oy = np.array(origins)[ix], np.array(origins)[iy]
    half = np.minimum(lab["box_side_px"].to_numpy(float), 0.9999 * TILE) / 2.0
    return pd.DataFrame({"ix": ix, "iy": iy, "cls": lab["class"].to_numpy(int), "mag": lab["mag"].to_numpy(float),
                         "x0": np.clip(x - half, ox, ox + TILE), "y0": np.clip(y - half, oy, oy + TILE),
                         "x1": np.clip(x + half, ox, ox + TILE), "y1": np.clip(y + half, oy, oy + TILE)})


def iou_matrix(a, b):
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def match_iou(pr, tr, ignored):
    out = {}
    for c in CLASSES:
        pm = (pr["cls"] == c).to_numpy()
        p = pr[pm]
        ign = ignored[pm]
        order = np.argsort(-p["score"].to_numpy(), kind="stable")
        p, ign = p.iloc[order], ign[order]
        t = tr[tr["cls"] == c]
        cand = [[] for _ in range(len(p))]
        if len(t) and len(p):
            pk = list(zip(p["ix"].to_numpy(), p["iy"].to_numpy()))
            tk = defaultdict(list)
            for j, key in enumerate(zip(t["ix"].to_numpy(), t["iy"].to_numpy())):
                tk[key].append(j)
            pboxes = p[["x0", "y0", "x1", "y1"]].to_numpy(float)
            tboxes = t[["x0", "y0", "x1", "y1"]].to_numpy(float)
            by_tile = defaultdict(list)
            for k, key in enumerate(pk):
                if key in tk:
                    by_tile[key].append(k)
            for key, ks in by_tile.items():
                js = tk[key]
                m = iou_matrix(pboxes[ks], tboxes[js])
                for a, k in enumerate(ks):
                    hits = np.flatnonzero(m[a] >= IOU_THRS[0])
                    cand[k] = [(js[h], float(m[a, h])) for h in hits]
        scores = p["score"].to_numpy(float)
        has = [k for k in range(len(p)) if cand[k]]
        per_thr = {}
        for thr in IOU_THRS:
            tp = np.zeros(len(p), dtype=bool)
            used = set()
            for k in has:
                best_j, best_iou = -1, thr
                for j, v in cand[k]:
                    if v >= best_iou and j not in used:
                        best_j, best_iou = j, v
                if best_j >= 0:
                    used.add(best_j)
                    tp[k] = True
            judged = tp | ~ign
            per_thr[float(thr)] = (scores[judged], tp[judged])
        out[c] = {"records": per_thr, "n_truth": int(len(t)), "mags": t["mag"].to_numpy(float)}
    return out


def pooled(per_field, fields, c, thr):
    s = np.concatenate([per_field[f][c]["records"][thr][0] for f in fields]) if fields else np.zeros(0)
    t = np.concatenate([per_field[f][c]["records"][thr][1] for f in fields]) if fields else np.zeros(0, bool)
    n = sum(per_field[f][c]["n_truth"] for f in fields)
    return s, t, n


def best_f1(scores, tps, n):
    if len(scores) == 0 or n == 0:
        return {"cutoff": float("nan"), "tp": 0, "fn": int(n), "fp": 0, "precision": float("nan"), "recall": 0.0, "f1": 0.0}
    order = np.argsort(-scores, kind="stable")
    ctp = np.cumsum(tps[order])
    k_all = np.arange(1, len(order) + 1)
    prec, rec = ctp / k_all, ctp / n
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    k = int(np.argmax(f1))
    return {"cutoff": float(scores[order][k]), "tp": int(ctp[k]), "fn": int(n - ctp[k]), "fp": int(k + 1 - ctp[k]),
            "precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k])}


def summarise_iou(per_field, fields, with_f1=True):
    res = {}
    for c, name in CLASSES.items():
        aps = {}
        for thr in IOU_THRS:
            s, t, n = pooled(per_field, fields, c, float(thr))
            aps[float(thr)] = eval_spec.average_precision(s, t, n)
        s, t, n = pooled(per_field, fields, c, 0.5)
        res[name] = {"n_truth": n, "ap50": aps[0.5], "ap75": aps[0.75], "ap50_95": float(np.mean(list(aps.values()))),
                     "ap_by_iou": aps, "at_best_f1_iou50": best_f1(s, t, n) if with_f1 else None}
    res["map50"] = float(np.mean([res[n]["ap50"] for n in CLASSES.values()]))
    res["map50_95"] = float(np.mean([res[n]["ap50_95"] for n in CLASSES.values()]))
    return res


def summarise_3px(per_field, fields):
    res = {}
    for c, name in CLASSES.items():
        s = np.concatenate([np.array([r[0] for r in per_field[f]["records"][c]], float) for f in fields])
        t = np.concatenate([np.array([r[1] for r in per_field[f]["records"][c]], bool) for f in fields])
        n = sum(per_field[f]["n_truth"][c] for f in fields)
        res[name] = {"n_truth": n, "ap": eval_spec.average_precision(s, t, n), "at_best_f1": best_f1(s, t, n)}
    res["map"] = float(np.mean([res[n]["ap"] for n in CLASSES.values()]))
    return res


def main():
    t_start = time.time()
    paths = load_config(f"config/paths_{APPROACH}.json")
    written = defaultdict(set)
    for n in os.listdir(paths[f"{SPLIT}_img_path"]):
        if n.endswith(".tiff"):
            f, ix, iy = eval_spec.tile_index(n[:-5])
            written[f].add((ix, iy))
    origins = box_recipes.tile_origins(eval_spec.IMG_SIZE, TILE, box_recipes.TILE_OVERLAP_EVAL)
    cores = eval_spec.core_bounds(origins)
    fields = sorted(f for f in written if FIELDS is None or f in FIELDS)
    log.info("start approach=%s split=%s fields=%d %s models=%s", APPROACH, SPLIT, len(fields), fields, [m[0] for m in MODELS])
    truth3, ignore, truthb = {}, {}, {}
    for f in fields:
        truth3[f], ignore[f] = eval_spec.field_truth_and_ignore(paths, f, written[f], cores)
        truthb[f] = box_truth(paths, f, written[f], cores, origins)
    n3 = {CLASSES[c]: int(sum((truth3[f]["cls"] == c).sum() for f in fields)) for c in CLASSES}
    nb = {CLASSES[c]: int(sum((truthb[f]["cls"] == c).sum() for f in fields)) for c in CLASSES}
    log.info("truth objects: centre route %s, box route %s", n3, nb)
    out = {"fields": fields, "truth_centre_route": n3, "truth_box_route": nb, "models": {}}
    per_model = {}
    for name, pred_path in MODELS:
        t0 = time.time()
        pr = load_predictions(pred_path, origins, cores)
        t_load = time.time() - t0
        rec3, recb, t3, tb = {}, {}, 0.0, 0.0
        for f in fields:
            pf = pr[pr["field"] == f].reset_index(drop=True)
            t1 = time.time()
            r, nt, mags = eval_spec.match_field(pf, truth3[f], ignore[f])
            rec3[f] = {"records": r, "n_truth": nt}
            t3 += time.time() - t1
            t1 = time.time()
            tree = cKDTree(ignore[f]) if len(ignore[f]) else None
            ign = tree.query_ball_point(pf[["x", "y"]].to_numpy(), MATCH_R_PX, return_length=True) > 0 if tree is not None and len(pf) else np.zeros(len(pf), bool)
            recb[f] = match_iou(pf, truthb[f], np.asarray(ign, bool))
            tb += time.time() - t1
        per_model[name] = recb
        out["models"][name] = {"predictions": int(len(pr)), "load_seconds": round(t_load, 1),
                               "centre_3px": summarise_3px(rec3, fields), "iou": summarise_iou(recb, fields),
                               "match_seconds_centre_3px": round(t3, 1), "match_seconds_iou": round(tb, 1)}
        m = out["models"][name]
        log.info("%s: %d predictions | 3px mAP %.3f | IoU mAP50 %.3f mAP50-95 %.3f | matching 3px %.0fs, IoU %.0fs",
                 name, len(pr), m["centre_3px"]["map"], m["iou"]["map50"], m["iou"]["map50_95"], t3, tb)
    if len(MODELS) >= 2:
        a, b = MODELS[0][0], MODELS[1][0]
        rng = np.random.default_rng(SEED)
        diffs = defaultdict(list)
        for _ in range(N_BOOT):
            sample = list(rng.choice(fields, len(fields)))
            sa, sb = summarise_iou(per_model[a], sample, False), summarise_iou(per_model[b], sample, False)
            diffs["map50"].append(sa["map50"] - sb["map50"])
            diffs["map50_95"].append(sa["map50_95"] - sb["map50_95"])
            for n in CLASSES.values():
                diffs[n + "_ap50"].append(sa[n]["ap50"] - sb[n]["ap50"])
                diffs[n + "_ap50_95"].append(sa[n]["ap50_95"] - sb[n]["ap50_95"])
        out["paired_difference"] = {"a": a, "b": b, "n_boot": N_BOOT,
                                    "ci95": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in diffs.items()}}
        log.info("paired bootstrap %s minus %s, 95%% CI: %s", a, b, out["paired_difference"]["ci95"])
    out["seconds"] = round(time.time() - t_start)
    if OUT_PATH:
        with open(OUT_PATH + ".part", "w") as fh:
            json.dump(out, fh, indent=1)
        os.replace(OUT_PATH + ".part", OUT_PATH)
    log.info("finished in %ds, written %s", out["seconds"], OUT_PATH)


if __name__ == "__main__":
    main()


# old
# lab = box_recipes.load_labels(paths, field, APPROACH, box_recipes.wcs_pixel_scale(w))
