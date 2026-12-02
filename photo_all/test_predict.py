import os
import json
import time

from ultralytics import YOLO

out = "runs/test-eval"
data = "objdetdata_photo_all.yaml"
names = {0: "quasar", 1: "star", 2: "galaxy"}
models = [("photo_all_sgd", "runs/train-yolov9s-12ch-photo_all-sgd/weights/best.pt")]
os.makedirs(out, exist_ok=True)
res = {}
for name, w in models:
    t0 = time.time()
    r = YOLO(w).val(data=data, split="test", imgsz=640, batch=16, device=-1, save_json=True, plots=False, conf=0.001,
                    iou=0.7, max_det=300, project=out, name=name, exist_ok=True, workers=8)
    idx = list(r.box.ap_class_index)
    res[name] = {"weights": w, "wall_seconds": round(time.time() - t0, 1), "speed_ms_per_image": r.speed,
                 "photo_label_all17": {n: {"ap50": float(r.box.ap50[idx.index(c)]), "ap50_95": float(r.box.ap[idx.index(c)])} for c, n in names.items() if c in idx}}
    json.dump(res, open(out + "/val_timing.json", "w"), indent=1)
    print("TESTTIMING", name, res[name], flush=True)
