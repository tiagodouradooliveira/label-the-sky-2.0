import os
import sys
import json
import time
import subprocess
from datetime import datetime

import numpy as np
import torch
import yaml

import ultralytics.data.base as ul_base
from ultralytics import YOLO
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import RANK
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.plotting import plot_labels
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.torch_utils import de_parallel

from config_loader import load_config, setup_logging

log = setup_logging("ablation")

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
EPOCHS = 30
NAMES = {0: "quasar", 1: "star", 2: "galaxy"}
BAND_INDEX = {"g": 0, "J0515": 1, "r": 2, "i": 3, "J0861": 4, "z": 5, "J0660": 6, "u": 7, "J0378": 8, "J0395": 9, "J0410": 10, "J0430": 11}
BASE = {"bands": None, "imgsz": 640, "seed": 0, "mosaic": 0.0, "close_mosaic": 10, "ignore": False}
ARMS = {
    "base_s0": {},
    "base_s1": {"seed": 1},
    "ignore": {"ignore": True},
    "bands5": {"bands": ["u", "g", "r", "i", "z"]},
    "bands3": {"bands": ["g", "r", "i"]},
    "img256": {"imgsz": 256},
    "mosaic": {"mosaic": 1.0, "close_mosaic": 3},
}
SPEC_ONLY = {"ignore"}
VIEW = "spec_idr6"
VIEW_PATHS = load_config(os.path.join(ROOT, "config", "paths_%s.json" % VIEW))
STATE = {"ignore": {}, "seed": 0}
DEVICE = int(os.environ["ABLATION_DEVICE"]) if os.environ.get("ABLATION_DEVICE", "").strip().isdigit() else -1


def arm_config(approach, arm):
    if arm not in ARMS:
        raise ValueError("unknown arm %s" % arm)
    if arm in SPEC_ONLY and approach != VIEW:
        raise ValueError("arm %s is specific to the spec approach" % arm)
    cfg = {**BASE, **ARMS[arm]}
    cfg["channels"] = len(cfg["bands"]) if cfg["bands"] else 12
    return cfg


def use_bands(bands):
    idx = [BAND_INDEX[b] for b in bands]
    orig = ul_base.imread

    def read(filename, flags=None):
        im = orig(filename) if flags is None else orig(filename, flags=flags)
        return None if im is None else np.ascontiguousarray(im[..., idx])

    ul_base.imread = read


def load_ignore(data_path, split):
    with np.load(os.path.join(data_path, "ignore_%s.npz" % split)) as z:
        stems, counts, boxes = z["stems"], z["counts"], z["boxes"]
    ends = np.cumsum(counts)
    return {str(s): boxes[a:b] for s, a, b in zip(stems, ends - counts, ends)}


def inject_ignore(labels, store):
    n = 0
    for lb in labels:
        b = store.get(os.path.splitext(os.path.basename(lb["im_file"]))[0])
        if b is None or not len(b):
            continue
        lb["cls"] = np.concatenate([lb["cls"], np.full((len(b), 1), -1.0, dtype=lb["cls"].dtype)])
        lb["bboxes"] = np.concatenate([lb["bboxes"], b[:, 1:5].astype(lb["bboxes"].dtype)])
        n += len(b)
    return n


def ignore_mask(points, boxes):
    valid = boxes.sum(-1) > 0
    x, y = points[:, 0], points[:, 1]
    inside = (x > boxes[..., 0:1]) & (x < boxes[..., 2:3]) & (y > boxes[..., 1:2]) & (y < boxes[..., 3:4])
    return (inside & valid.unsqueeze(-1)).any(1)


class IgnoreDetectionLoss(v8DetectionLoss):
    def __call__(self, preds, batch):
        ign = batch["cls"].view(-1) < 0
        if not bool(ign.any()):
            return super().__call__(preds, batch)
        keep = ~ign
        loss = torch.zeros(3, device=self.device)
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1)
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)
        scale = imgsz[[1, 0, 1, 0]]
        bi, bc, bb = batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]
        targets = self.preprocess(torch.cat((bi[keep], bc[keep], bb[keep]), 1).to(self.device), batch_size, scale_tensor=scale)
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        target_scores_sum = max(target_scores.sum(), 1)
        ign_boxes = self.preprocess(torch.cat((bi[ign], bc[ign], bb[ign]), 1).to(self.device), batch_size, scale_tensor=scale)[..., 1:5]
        ignored = ignore_mask(anchor_points * stride_tensor, ign_boxes) & ~fg_mask.bool()
        self.last_ignored = int(ignored.sum())
        bce = self.bce(pred_scores, target_scores.to(dtype)) * (~ignored).unsqueeze(-1).to(dtype)
        loss[1] = bce.sum() / target_scores_sum
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return loss * batch_size, loss.detach()


class AblationTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode == "train" and STATE["ignore"]:
            n = inject_ignore(ds.labels, STATE["ignore"])
            log.info("ignore regions: %d boxes added to %d training tiles", n, len(ds.labels))
        return ds

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode == "val":
            return super().get_dataloader(dataset_path, self.args.batch, rank, mode)
        if STATE["seed"] == 0:
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        batch = min(batch_size, len(dataset))
        nd = torch.cuda.device_count()
        generator = torch.Generator()
        generator.manual_seed(6148914691236517205 + RANK + STATE["seed"])
        return InfiniteDataLoader(dataset=dataset, batch_size=batch, shuffle=True, num_workers=min(os.cpu_count() // max(nd, 1), self.args.workers),
                                  sampler=None, pin_memory=nd > 0, collate_fn=getattr(dataset, "collate_fn", None),
                                  worker_init_fn=seed_worker, generator=generator, drop_last=False)

    def _setup_train(self, world_size):
        super()._setup_train(world_size)
        if STATE["ignore"]:
            m = de_parallel(self.model)
            m.criterion = IgnoreDetectionLoss(m)
            log.info("ignore-region loss installed")

    def plot_training_labels(self):
        labels = self.train_loader.dataset.labels
        keep = [lb["cls"][:, 0] >= 0 for lb in labels]
        boxes = np.concatenate([lb["bboxes"][k] for lb, k in zip(labels, keep)], 0)
        cls = np.concatenate([lb["cls"][k] for lb, k in zip(labels, keep)], 0)
        plot_labels(boxes, cls.squeeze(), names=self.data["names"], save_dir=self.save_dir, on_plot=self.on_plot)


def write_yaml(path, data_path, channels, train, val, test=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d = {"path": data_path, "train": train, "val": val, "test": test or VIEW_PATHS["test_img_path"], "channels": channels, "names": NAMES}
    with open(path + ".part", "w") as fh:
        yaml.safe_dump(d, fh, sort_keys=False)
    os.replace(path + ".part", path)
    return path


def write_json(path, obj):
    with open(path + ".part", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".part", path)


def check_dataset():
    m = os.path.join(VIEW_PATHS["data_path"], "manifest.json")
    if not os.path.exists(m):
        raise RuntimeError("dataset manifest missing: %s" % m)
    man = json.load(open(m))
    bad = {s: v["mismatched_tiles"] for s, v in man["splits"].items() if v["mismatched_tiles"]}
    if bad:
        raise RuntimeError("dataset has tiles whose labels did not reproduce photo_all: %s" % bad)
    return man


def finished(last):
    return os.path.exists(last) and torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) == -1


def train_args(cfg, data_yaml, name, project, epochs=EPOCHS, **over):
    a = dict(data=data_yaml, epochs=epochs, patience=0, save_period=5, batch=14, imgsz=cfg["imgsz"], save=True, device=DEVICE, workers=8,
             cache=False, project=project, name=name, exist_ok=False, pretrained=False, optimizer="SGD", seed=cfg["seed"],
             deterministic=True, single_cls=False, classes=[0, 1, 2], resume=False, amp=False, lr0=0.01, lrf=0.01, momentum=0.937,
             weight_decay=0.0005, box=7.5, cls=0.5, dfl=1.5, nbs=64, dropout=0.0, val=True, plots=True, warmup_epochs=3.0,
             warmup_momentum=0.8, warmup_bias_lr=0.1, close_mosaic=cfg["close_mosaic"], cos_lr=False, hsv_h=0.0, hsv_s=0.0,
             hsv_v=0.0, bgr=0.0, degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0, flipud=0.5, fliplr=0.5,
             mosaic=cfg["mosaic"], mixup=0.0, cutmix=0.0, copy_paste=0.0, erasing=0.0)
    a.update(over)
    return a


def setup_arm(cfg, data_path):
    if cfg["bands"]:
        use_bands(cfg["bands"])
    STATE["seed"] = cfg["seed"]
    if cfg["ignore"]:
        STATE["ignore"] = load_ignore(data_path, "train")
        log.info("ignore store: %d tiles, %d boxes", len(STATE["ignore"]), sum(len(v) for v in STATE["ignore"].values()))


def train(approach, arm):
    cfg = arm_config(approach, arm)
    paths = load_config(os.path.join(ROOT, "config", "paths_%s.json" % approach))
    man = check_dataset()
    name = "%s-%s" % (approach, arm)
    project = os.path.join(ROOT, "runs")
    run_dir = os.path.join(project, name)
    marker = os.path.join(run_dir, "ablation_train.json")
    if os.path.exists(marker):
        log.info("%s already trained", name)
        return
    setup_arm(cfg, paths["data_path"])
    data_yaml = write_yaml(os.path.join(ROOT, "yamls", name + ".yaml"), paths["data_path"], cfg["channels"],
                           train=paths["train_img_path"], val=VIEW_PATHS["val_img_path"])
    last = os.path.join(run_dir, "weights", "last.pt")
    t0 = time.time()
    log.info("train %s on device %s, config %s data %s (train %s, val %s)", name, DEVICE, cfg, data_yaml, paths["train_img_path"], VIEW_PATHS["val_img_path"])
    if finished(last):
        log.info("%s: last.pt is a finished checkpoint", name)
    elif os.path.exists(last):
        log.info("%s: resuming from %s", name, last)
        YOLO(last).train(resume=True, trainer=AblationTrainer, device=DEVICE)
    else:
        if os.path.exists(run_dir):
            moved = run_dir + ".incomplete-" + datetime.now().strftime("%Y%m%d-%H%M%S")
            os.rename(run_dir, moved)
            log.info("moved an incomplete run without weights to %s", moved)
        YOLO("yolov9s.yaml").train(trainer=AblationTrainer, **train_args(cfg, data_yaml, name, project))
    write_json(marker, {"approach": approach, "arm": arm, "config": cfg, "train_images": paths["train_img_path"],
                        "val_images": VIEW_PATHS["val_img_path"], "dataset_manifest": man["splits"],
                        "seconds": round(time.time() - t0), "finished": datetime.now().isoformat(timespec="seconds")})
    log.info("finished training %s in %.1f h", name, (time.time() - t0) / 3600)


def native_ap(r):
    idx = list(r.box.ap_class_index)
    return {n: {"ap50": float(r.box.ap50[idx.index(c)]), "ap50_95": float(r.box.ap[idx.index(c)])} for c, n in NAMES.items() if c in idx}


def evaluate(approach, arm, split="val", ckpts=("last", "best"), name=None, images=None, fields="all", bands_set=False):
    cfg = arm_config(approach, arm)
    name = name or "%s-%s" % (approach, arm)
    run_dir = os.path.join(ROOT, "runs", name)
    out_dir = os.path.join(run_dir, "ablation_eval")
    summary_path = os.path.join(out_dir, "summary_%s.json" % split)
    if os.path.exists(summary_path):
        log.info("%s already evaluated on %s", name, split)
        return
    if cfg["bands"] and not bands_set:
        use_bands(cfg["bands"])
    eval_yaml = write_yaml(os.path.join(ROOT, "yamls", "%s-eval-%s.yaml" % (name, split)), VIEW_PATHS["data_path"], cfg["channels"],
                           train=VIEW_PATHS["train_img_path"], val=images or VIEW_PATHS["%s_img_path" % split])
    base_dir = os.path.join(ROOT, "runs", "%s-base_s0" % approach, "ablation_eval")
    summary = {"approach": approach, "arm": arm, "config": cfg, "split": split, "view": VIEW, "tiles": images or VIEW_PATHS["%s_img_path" % split],
               "fields": fields, "checkpoints": {}}
    for ck in ckpts:
        tag = "%s-%s" % (split, ck)
        t0 = time.time()
        r = YOLO(os.path.join(run_dir, "weights", ck + ".pt")).val(data=eval_yaml, split="val", imgsz=cfg["imgsz"], batch=16, device=DEVICE,
                                                                   save_json=True, plots=False, conf=0.001, iou=0.7, max_det=300,
                                                                   project=out_dir, name=tag, exist_ok=True, workers=8, verbose=False)
        t_val = time.time() - t0
        pred = os.path.join(out_dir, tag, "predictions.json")
        spec_out = os.path.join(out_dir, tag, "eval_spec_iou_%s.json" % split)
        models = ["%s=%s" % (arm, pred)]
        base_pred = os.path.join(base_dir, tag, "predictions.json")
        if arm != "base_s0" and os.path.exists(base_pred):
            models.append("base_s0=%s" % base_pred)
        subprocess.run([PY, "-u", "eval_spec_iou.py", VIEW, split, fields, spec_out] + models, check=True, cwd=ROOT)
        subprocess.run([PY, "-u", "eval_spec.py", VIEW, pred, split], check=True, cwd=ROOT)
        subprocess.run([PY, "-u", "spec_confusion.py", VIEW, pred, split], check=True, cwd=ROOT)
        s = json.load(open(spec_out))
        m = s["models"][arm]
        summary["checkpoints"][ck] = {
            "spec_iou": {k: m["iou"][k] for k in ("map50", "map50_95")} | {n: {k: m["iou"][n][k] for k in ("n_truth", "ap50", "ap75", "ap50_95", "at_best_f1_iou50")} for n in NAMES.values()},
            "spec_3px": {"map": m["centre_3px"]["map"]} | {n: {k: m["centre_3px"][n][k] for k in ("n_truth", "ap", "at_best_f1")} for n in NAMES.values()},
            "paired_vs_base_s0": s.get("paired_difference"),
            "native_spec_label_ap": native_ap(r),
            "val_seconds": round(t_val),
            "predictions": m["predictions"],
        }
        log.info("%s %s: spectroscopic IoU mAP50 %.4f mAP50-95 %.4f, 3px mAP %.4f, native spec-label AP %s", name, tag, m["iou"]["map50"],
                 m["iou"]["map50_95"], m["centre_3px"]["map"], summary["checkpoints"][ck]["native_spec_label_ap"])
    write_json(summary_path, summary)


def report(approach, split="val"):
    out = {"approach": approach, "split": split, "view": VIEW, "generated": datetime.now().isoformat(timespec="seconds"), "arms": {}}
    for arm in ARMS:
        p = os.path.join(ROOT, "runs", "%s-%s" % (approach, arm), "ablation_eval", "summary_%s.json" % split)
        if not os.path.exists(p):
            continue
        for ck, c in json.load(open(p))["checkpoints"].items():
            ci = (c.get("paired_vs_base_s0") or {}).get("ci95")
            out["arms"].setdefault(arm, {})[ck] = {
                "spec_map50": c["spec_iou"]["map50"], "spec_map50_95": c["spec_iou"]["map50_95"], "spec_3px_map": c["spec_3px"]["map"],
                "spec_ap50": {n: c["spec_iou"][n]["ap50"] for n in NAMES.values()},
                "spec_ap50_95": {n: c["spec_iou"][n]["ap50_95"] for n in NAMES.values()},
                "diff_vs_base_s0_ci95": ci,
            }
            log.info("%-8s %-4s spectroscopic IoU mAP50 %.4f mAP50-95 %.4f | 3px %.4f | AP50-95 q/s/g %s | minus base_s0, mAP50-95 95%% CI %s",
                     arm, ck, c["spec_iou"]["map50"], c["spec_iou"]["map50_95"], c["spec_3px"]["map"],
                     ["%.3f" % c["spec_iou"][n]["ap50_95"] for n in NAMES.values()], (ci or {}).get("map50_95"))
    write_json(os.path.join(ROOT, "runs", "ablation_%s_%s.json" % (approach, split)), out)


def smoke(approach, arm, n_train=280, n_val=112):
    cfg = arm_config(approach, arm)
    paths = load_config(os.path.join(ROOT, "config", "paths_%s.json" % approach))
    setup_arm(cfg, paths["data_path"])
    lists = os.path.join(ROOT, "yamls", "smoke")
    os.makedirs(lists, exist_ok=True)
    rng = np.random.default_rng(0)
    picks = {}
    for split, n, src in (("train", n_train, paths["train_img_path"]), ("val", n_val, VIEW_PATHS["val_img_path"])):
        files = sorted(f for f in os.listdir(src) if f.endswith(".tiff"))
        picks[split] = os.path.join(lists, "%s_%s.txt" % (approach, split))
        with open(picks[split], "w") as fh:
            fh.write("".join(os.path.join(src, f) + "\n" for f in sorted(rng.choice(files, min(n, len(files)), replace=False))))
    data_yaml = write_yaml(os.path.join(lists, "%s-%s.yaml" % (approach, arm)), paths["data_path"], cfg["channels"], train=picks["train"], val=picks["val"])
    name = "smoke-%s-%s" % (approach, arm)
    t0 = time.time()
    YOLO("yolov9s.yaml").train(trainer=AblationTrainer, **train_args(cfg, data_yaml, name, os.path.join(ROOT, "runs"), epochs=2,
                                                                     exist_ok=True, save_period=-1, close_mosaic=1 if cfg["mosaic"] else 0))
    w = os.path.join(ROOT, "runs", name, "weights", "last.pt")
    first = next(iter(torch.load(w, map_location="cpu", weights_only=False)["model"].parameters())).shape
    log.info("smoke %s trained in %.0fs, first conv %s, gpu peak reserved %.2f GB", name, time.time() - t0, tuple(first),
             torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0)
    field = "STRIPE82-0020"
    vlist = os.path.join(lists, "view_val_%s.txt" % field)
    with open(vlist, "w") as fh:
        fh.write("".join(os.path.join(VIEW_PATHS["val_img_path"], f) + "\n" for f in sorted(os.listdir(VIEW_PATHS["val_img_path"]))
                         if f.startswith(field) and f.endswith(".tiff")))
    evaluate(approach, arm, split="val", ckpts=("last",), name=name, images=vlist, fields=field, bands_set=True)
    log.info("smoke %s eval ok", name)


def memcheck(approach, arm, hours=0.05):
    cfg = arm_config(approach, arm)
    paths = load_config(os.path.join(ROOT, "config", "paths_%s.json" % approach))
    setup_arm(cfg, paths["data_path"])
    name = "memcheck-%s-%s" % (approach, arm)
    data_yaml = write_yaml(os.path.join(ROOT, "yamls", name + ".yaml"), paths["data_path"], cfg["channels"],
                           train=paths["train_img_path"], val=VIEW_PATHS["val_img_path"])
    YOLO("yolov9s.yaml").train(trainer=AblationTrainer, **train_args(cfg, data_yaml, name, os.path.join(ROOT, "runs"), exist_ok=True,
                                                                     time=hours, plots=False, save_period=-1))
    log.info("memcheck %s done, gpu peak reserved %.2f GB", name, torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0)


def selftest():
    from types import SimpleNamespace
    from ultralytics.nn.tasks import DetectionModel
    torch.manual_seed(0)
    m = DetectionModel("yolov9s.yaml", nc=3, ch=12, verbose=False)
    m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    m.train()
    preds = m(torch.rand(2, 12, 640, 640))
    real = {"batch_idx": torch.tensor([0.0, 0.0, 1.0]), "cls": torch.tensor([[0.0], [2.0], [1.0]]),
            "bboxes": torch.tensor([[0.30, 0.30, 0.05, 0.05], [0.60, 0.60, 0.10, 0.10], [0.50, 0.50, 0.04, 0.04]])}

    def with_ignore(boxes, idx):
        return {"batch_idx": torch.cat([real["batch_idx"], torch.tensor(idx, dtype=torch.float32)]),
                "cls": torch.cat([real["cls"], -torch.ones(len(idx), 1)]),
                "bboxes": torch.cat([real["bboxes"], torch.tensor(boxes, dtype=torch.float32)])}

    stock = v8DetectionLoss(m)(preds, real)[1]
    mine = IgnoreDetectionLoss(m)
    same = mine(preds, real)[1]
    tiny = mine(preds, with_ignore([[0.9012, 0.9012, 0.0005, 0.0005]], [0]))[1]
    n_tiny = mine.last_ignored
    big = mine(preds, with_ignore([[0.15, 0.80, 0.20, 0.20], [0.80, 0.20, 0.25, 0.25]], [0, 1]))[1]
    n_big = mine.last_ignored
    over = mine(preds, with_ignore([[0.30, 0.30, 0.20, 0.20]], [0]))[1]
    log.info("selftest stock %s | no-ignore %s | tiny ignore (%d anchors) %s | big ignore (%d anchors) %s | ignore over a real object (%d anchors) %s",
             stock.tolist(), same.tolist(), n_tiny, tiny.tolist(), n_big, big.tolist(), mine.last_ignored, over.tolist())
    assert torch.equal(stock, same)
    assert n_tiny == 0 and torch.allclose(stock, tiny, rtol=0, atol=1e-6)
    assert n_big > 0 and big[1] < stock[1] and torch.allclose(big[[0, 2]], stock[[0, 2]], rtol=0, atol=1e-6)
    assert mine.last_ignored > 0 and torch.allclose(over[[0, 2]], stock[[0, 2]], rtol=0, atol=1e-6)
    pts = torch.tensor([[10.0, 10.0], [50.0, 50.0], [200.0, 200.0]])
    bx = torch.tensor([[[0.0, 0.0, 20.0, 20.0], [40.0, 40.0, 60.0, 60.0], [0.0, 0.0, 0.0, 0.0]]])
    assert ignore_mask(pts, bx).tolist() == [[True, True, False]]
    log.info("selftest passed")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
        raise SystemExit(0)
    cmd, approach = sys.argv[1], sys.argv[2]
    if cmd == "train":
        train(approach, sys.argv[3])
    elif cmd == "eval":
        evaluate(approach, sys.argv[3], split="val")
    elif cmd == "test":
        evaluate(approach, sys.argv[3], split="test")
    elif cmd == "report":
        report(approach, sys.argv[3] if len(sys.argv) > 3 else "val")
    elif cmd == "smoke":
        smoke(approach, sys.argv[3])
    elif cmd == "memcheck":
        memcheck(approach, sys.argv[3])
    else:
        raise SystemExit("usage: ablation.py selftest | train|eval|test|smoke <approach> <arm> | report <approach> [val|test]")


# old
# def load_ignore(data_path, split):
#     z = np.load(os.path.join(data_path, "ignore_%s.npz" % split))
#     ends = np.cumsum(z["counts"])
#     return {str(s): z["boxes"][a:b] for s, a, b in zip(z["stems"], ends - z["counts"], ends)}
