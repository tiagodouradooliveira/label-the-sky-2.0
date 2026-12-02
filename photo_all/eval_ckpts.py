import os
import sys
import json
import time
import subprocess

import numpy as np
from ultralytics import YOLO

from config_loader import load_config, setup_logging

APPROACH = sys.argv[1] if len(sys.argv) > 1 else "photo_all"
RUN = sys.argv[2] if len(sys.argv) > 2 else f"train-yolov9s-12ch-{APPROACH}"
WEIGHTS = sys.argv[3:]

log = setup_logging("eval_ckpts")

paths = load_config(f"config/paths_{APPROACH}.json")
root = paths["root_path"]
run_dir = os.path.join(root, "runs", RUN)
data_yaml = os.path.join(root, f"objdetdata_{APPROACH}.yaml")
eval_dir = os.path.join(run_dir, "protocol_eval")
out_path = os.path.join(eval_dir, "protocol_eval.ndjson")
IMGSZ = 640
CLASSES = {0: "quasar", 1: "star", 2: "galaxy"}


def class_ap(box):
    idx = list(box.ap_class_index)
    return {CLASSES[c]: {"ap50": float(box.ap50[idx.index(c)]), "ap50_95": float(box.ap[idx.index(c)])} if c in idx else None
            for c in CLASSES}


def main():
    os.makedirs(eval_dir, exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["weights"] for l in open(out_path) if l.strip()}
    weights = WEIGHTS or sorted(f for f in os.listdir(os.path.join(run_dir, "weights")) if f.endswith(".pt"))
    log.info("start approach=%s run=%s weights=%s, %d already scored", APPROACH, run_dir, weights, len(done))
    for w in weights:
        name = os.path.splitext(w)[0]
        if name in done:
            continue
        t0 = time.time()
        r = YOLO(os.path.join(run_dir, "weights", w)).val(data=data_yaml, split="val", imgsz=IMGSZ, batch=16, device=-1, save_json=True,
                                                         plots=False, conf=0.001, iou=0.7, max_det=300, project=eval_dir, name=name,
                                                         exist_ok=True, workers=8)
        photo = class_ap(r.box)
        pred = os.path.join(eval_dir, name, "predictions.json")
        subprocess.run([sys.executable, "eval_spec.py", APPROACH, pred, "val"], check=True)
        spec = json.load(open(os.path.join(eval_dir, name, "spec_eval_val.json")))
        terms = {"quasar": spec["quasar"]["ap"],
                 "star": 0.1 * photo["star"]["ap50"] + 0.9 * photo["star"]["ap50_95"],
                 "galaxy": 0.1 * photo["galaxy"]["ap50"] + 0.9 * photo["galaxy"]["ap50_95"]}
        rec = {"weights": name, "fitness": float(np.mean(list(terms.values()))), "terms": terms, "photo": photo,
               "spec": {n: {k: spec[n][k] for k in ("ap", "ap_ci95", "n_truth", "best_f1", "precision_at_best_f1", "recall_at_best_f1")} for n in CLASSES.values()},
               "ultralytics_fitness": float(r.fitness), "seconds": round(time.time() - t0)}
        with open(out_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        log.info("%s fitness %.4f terms %s ultralytics fitness %.4f in %ds", name, rec["fitness"], terms, rec["ultralytics_fitness"], rec["seconds"])
    log.info("finished")


if __name__ == "__main__":
    main()


# old
#         r = YOLO(...).val(data=data_yaml, split="val", imgsz=IMGSZ, batch=16, device=0, ...)
