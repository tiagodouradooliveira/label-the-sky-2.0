import os
import sys
import json
import subprocess

from config_loader import load_config, setup_logging

log = setup_logging("rescore_photo_test")

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
VIEW = "spec_idr6"
SRC = os.path.join(os.path.dirname(ROOT), "photo_all", "runs", "test-eval", "photo_all_sgd", "predictions.json")
OUT_DIR = os.path.join(ROOT, "runs", "photo_all-mosaic", "ablation_eval", "test-last")


def write_json(path, obj):
    with open(path + ".part", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".part", path)


def main():
    view = load_config(os.path.join(ROOT, "config", "paths_%s.json" % VIEW))
    stems = {n[:-5] for n in os.listdir(view["test_img_path"]) if n.endswith(".tiff")}
    preds = json.load(open(SRC))
    kept = [p for p in preds if str(p["image_id"]) in stems]
    ref = os.path.join(OUT_DIR, "reference_photo_all_best_on_spec_tiles.json")
    write_json(ref, kept)
    log.info("kept %d of %d reference test predictions on %d spec test tiles", len(kept), len(preds), len(stems))
    del preds, kept
    out = os.path.join(OUT_DIR, "eval_spec_iou_test_vs_reference.json")
    subprocess.run([PY, "-u", "eval_spec_iou.py", VIEW, "test", "all", out, "photo_all_mosaic=%s" % os.path.join(OUT_DIR, "predictions.json"),
                    "photo_all_reference=%s" % ref], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
