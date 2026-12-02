import os
import json
import math

from torch import optim
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER

PATIENCE = 5
MIN_DELTA = 0.001
COOLDOWN_FRAC = 0.2
COOLDOWN_MIN = 2
FINAL_SCALE = 0.01
STATE_FILE = "wsd_state.json"


def wsd_step(trainer):
    s = trainer.wsd
    epoch = trainer.epoch + 1
    if epoch == s["last_epoch"]:
        return
    s["last_epoch"] = epoch
    fitness = None if trainer.fitness is None else float(trainer.fitness)
    s["history"].append({"epoch": epoch, "phase": s["phase"], "scale": s["scale"], "fitness": fitness})
    if s["phase"] == "warmup":
        nb = len(trainer.train_loader)
        warmup = math.ceil(max(round(trainer.args.warmup_epochs * nb), 100) / nb) if trainer.args.warmup_epochs > 0 else 0
        if epoch >= warmup:
            s["phase"] = "stable"
    elif s["phase"] == "stable" and fitness is not None:
        if s["best"] is None or fitness > s["best"] + MIN_DELTA:
            s["best"], s["best_epoch"], s["bad"] = fitness, epoch, 0
        else:
            s["bad"] += 1
        if s["bad"] >= PATIENCE:
            s["phase"], s["cooldown_start"] = "cooldown", epoch
            s["cooldown_len"] = max(COOLDOWN_MIN, round(COOLDOWN_FRAC * epoch))
    if s["phase"] == "cooldown":
        done = epoch - s["cooldown_start"]
        if done >= s["cooldown_len"]:
            s["phase"] = "done"
            trainer.stop = True
        else:
            s["scale"] = FINAL_SCALE + (1.0 - FINAL_SCALE) * (1.0 - math.sqrt((done + 1) / s["cooldown_len"]))
    path = os.path.join(trainer.save_dir, STATE_FILE)
    with open(path + ".part", "w") as fh:
        json.dump(s, fh, indent=1)
    os.replace(path + ".part", path)
    LOGGER.info("wsd epoch %d phase %s fitness %s best %s at epoch %s bad %d next lr scale %.4f",
                epoch, s["phase"], fitness, s["best"], s["best_epoch"], s["bad"], s["scale"])


class WSDTrainer(DetectionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wsd = {"phase": "warmup", "scale": 1.0, "best": None, "best_epoch": None, "bad": 0,
                    "cooldown_start": None, "cooldown_len": None, "last_epoch": 0, "history": []}
        self.add_callback("on_fit_epoch_end", wsd_step)

    def _setup_scheduler(self):
        path = os.path.join(self.save_dir, STATE_FILE)
        if self.args.resume and os.path.exists(path):
            self.wsd = json.load(open(path))
        self.lf = lambda x: self.wsd["scale"]
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)
