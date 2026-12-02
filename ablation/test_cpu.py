import os
import sys
import time

from ultralytics import YOLO

import ablation

ablation.DEVICE = "cpu"


def smoke(approach, arm, n=32):
    d = os.path.join(ablation.ROOT, "runs", "smoke-test-cpu-%s-%s" % (approach, arm))
    os.makedirs(d, exist_ok=True)
    img_dir = ablation.VIEW_PATHS["test_img_path"]
    tiles = sorted(t for t in os.listdir(img_dir) if t.endswith(".tiff"))[:n]
    lst = os.path.join(d, "tiles.txt")
    with open(lst, "w") as fh:
        fh.write("".join(os.path.join(img_dir, t) + "\n" for t in tiles))
    cfg = ablation.arm_config(approach, arm)
    data = ablation.write_yaml(os.path.join(d, "data.yaml"), ablation.VIEW_PATHS["data_path"], cfg["channels"], train=lst, val=lst)
    t0 = time.time()
    YOLO(os.path.join(ablation.ROOT, "runs", "%s-%s" % (approach, arm), "weights", "last.pt")).val(
        data=data, split="val", imgsz=cfg["imgsz"], batch=16, device="cpu", plots=False, project=d, name="val", exist_ok=True,
        workers=4, verbose=False)
    print("smoke ok: %d test tiles on cpu in %.1f s" % (len(tiles), time.time() - t0), flush=True)


if __name__ == "__main__":
    approach, arm, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "smoke":
        smoke(approach, arm)
    else:
        ablation.evaluate(approach, arm, split="test", ckpts=("last",))
