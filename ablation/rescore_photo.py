import os
import sys
import json
import time
import subprocess
from datetime import datetime

from config_loader import load_config, setup_logging

log = setup_logging("rescore_photo")

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
VIEW = "spec_idr6"
SRC_RUN = os.path.join(os.path.dirname(ROOT), "photo_all", "runs", "train-yolov9s-12ch-photo_all-sgd")
DST = os.path.join(ROOT, "runs", "photo_all-base_s0")
SPEC_BASE = os.path.join(ROOT, "runs", "spec_idr6-base_s0", "ablation_eval")
NAMES = ("quasar", "star", "galaxy")


def write_json(path, obj):
    with open(path + ".part", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".part", path)


def main():
    view = load_config(os.path.join(ROOT, "config", "paths_%s.json" % VIEW))
    stems = {n[:-5] for n in os.listdir(view["val_img_path"]) if n.endswith(".tiff")}
    summary = {"approach": "photo_all", "arm": "base_s0", "split": "val", "view": VIEW, "tiles": view["val_img_path"],
               "source_run": SRC_RUN, "source_predictions": "protocol_eval/<ckpt>/predictions.json restricted to the spec val tiles",
               "checkpoints": {}}
    for ck in ("last", "best"):
        t0 = time.time()
        out_dir = os.path.join(DST, "ablation_eval", "val-%s" % ck)
        os.makedirs(out_dir, exist_ok=True)
        preds = json.load(open(os.path.join(SRC_RUN, "protocol_eval", ck, "predictions.json")))
        kept = [p for p in preds if str(p["image_id"]) in stems]
        pred = os.path.join(out_dir, "predictions.json")
        write_json(pred, kept)
        log.info("%s: kept %d of %d predictions on %d spec val tiles", ck, len(kept), len(preds), len(stems))
        del preds, kept
        spec_out = os.path.join(out_dir, "eval_spec_iou_val.json")
        spec_base = os.path.join(SPEC_BASE, "val-%s" % ck, "predictions.json")
        subprocess.run([PY, "-u", "eval_spec_iou.py", VIEW, "val", "all", spec_out, "photo_all=%s" % pred, "spec_base_s0=%s" % spec_base],
                       check=True, cwd=ROOT)
        subprocess.run([PY, "-u", "eval_spec.py", VIEW, pred, "val"], check=True, cwd=ROOT)
        subprocess.run([PY, "-u", "spec_confusion.py", VIEW, pred, "val"], check=True, cwd=ROOT)
        s = json.load(open(spec_out))
        m = s["models"]["photo_all"]
        summary["checkpoints"][ck] = {
            "spec_iou": {k: m["iou"][k] for k in ("map50", "map50_95")} | {n: {k: m["iou"][n][k] for k in ("n_truth", "ap50", "ap75", "ap50_95", "at_best_f1_iou50")} for n in NAMES},
            "spec_3px": {"map": m["centre_3px"]["map"]} | {n: {k: m["centre_3px"][n][k] for k in ("n_truth", "ap", "at_best_f1")} for n in NAMES},
            "paired_photo_minus_spec_base_s0": s.get("paired_difference"),
            "spec_base_s0": {"map50": s["models"]["spec_base_s0"]["iou"]["map50"], "map50_95": s["models"]["spec_base_s0"]["iou"]["map50_95"],
                             "centre_3px_map": s["models"]["spec_base_s0"]["centre_3px"]["map"]},
            "predictions": m["predictions"],
            "seconds": round(time.time() - t0),
        }
        log.info("photo_all %s on spec tiles: IoU mAP50 %.4f mAP50-95 %.4f 3px %.4f | paired photo minus spec base_s0 CI %s", ck,
                 m["iou"]["map50"], m["iou"]["map50_95"], m["centre_3px"]["map"], (s.get("paired_difference") or {}).get("ci95"))
    write_json(os.path.join(DST, "ablation_eval", "summary_val.json"), summary)
    write_json(os.path.join(DST, "ablation_train.json"), {"approach": "photo_all", "arm": "base_s0", "imported_from": SRC_RUN,
                                                          "note": "same recipe as ablation base_s0; evaluated by rescore_photo.py",
                                                          "finished": datetime.now().isoformat(timespec="seconds")})
    log.info("written %s", DST)


if __name__ == "__main__":
    main()
