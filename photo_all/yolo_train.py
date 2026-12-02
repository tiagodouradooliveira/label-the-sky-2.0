import os
import sys

import yaml
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

import lr_schedule
from config_loader import load_config, setup_logging

APPROACH = sys.argv[1] if len(sys.argv) > 1 else "photo_all"

log = setup_logging("yolo_train")

paths = load_config(f"config/paths_{APPROACH}.json")
data_yaml_filename = sys.argv[2] if len(sys.argv) > 2 else f"objdetdata_{APPROACH}.yaml"
run_name = sys.argv[4] if len(sys.argv) > 4 else f"train-yolov9s-12ch-{APPROACH}-wsd"

model_yaml = "yolov9s.yaml"

IMGSZ = 640

classes = [0, 1, 2]

data_yaml_path = os.path.join(paths["root_path"], data_yaml_filename)
project_dir = os.path.join(paths["root_path"], "runs")

single_cls = False

seed = 0
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 120
patience = 0
save_period = 5
batch = 14
optimizer = "SGD"
TUNED = os.path.join(project_dir, f"tune-yolov9s-12ch-{APPROACH}-wsd", "best_hyperparameters.yaml")
tuned = yaml.safe_load(open(TUNED)) if os.path.exists(TUNED) else {}

lr0 = tuned.get("lr0", 0.01)
momentum = tuned.get("momentum", 0.937)
warmup_epochs = tuned.get("warmup_epochs", 3.0)
warmup_momentum = tuned.get("warmup_momentum", 0.8)
weight_decay = tuned.get("weight_decay", 0.0005)
box = tuned.get("box", 7.5)
cls = tuned.get("cls", 0.5)
dfl = tuned.get("dfl", 1.5)
cls_pw = tuned.get("cls_pw", 1.0)
degrees = 0.0
flipud = 0.5
fliplr = 0.5
nbs = 64
dropout = 0.0
scale = 0.0
mosaic = 0.0
hsv_h = 0.0
hsv_s = 0.0
hsv_v = 0.0
translate = 0.0
shear = 0.0
perspective = 0.0
bgr = 0.0
mixup = 0.0
cutmix = 0.0
copy_paste = 0.0
erasing = 0.0

log.info("start approach=%s data=%s project=%s name=%s tuned_hparams=%s epochs=%d batch=%d", APPROACH, data_yaml_path, project_dir, run_name, bool(tuned), epochs, batch)
model = YOLO(model_yaml)

extra = {"cls_pw": cls_pw} if "cls_pw" in DEFAULT_CFG_DICT else {}

model.train(trainer=lr_schedule.WSDTrainer,
        data=data_yaml_path,
        epochs=epochs,
        patience=patience,
        save_period=save_period,
        batch=batch,
        imgsz=IMGSZ,
        save=True,
        device=-1,
        workers=8,
        cache=False,
        project=project_dir,
        name=run_name,
        exist_ok=False,
        pretrained=False,
        optimizer=optimizer,
        seed=seed,
        deterministic=True,
        single_cls=single_cls,
        classes=classes,
        resume=False,
        amp=False,
        lr0=lr0,
        momentum=momentum,
        weight_decay=weight_decay,
        box=box,
        cls=cls,
        dfl=dfl,
        nbs=nbs,
        dropout=dropout,
        val=True,
        plots=True,
        warmup_epochs=warmup_epochs,
        warmup_momentum=warmup_momentum,
        close_mosaic=0,
        hsv_h=hsv_h,
        hsv_s=hsv_s,
        hsv_v=hsv_v,
        bgr=bgr,
        degrees=degrees,
        translate=translate,
        scale=scale,
        shear=shear,
        perspective=perspective,
        flipud=flipud,
        fliplr=fliplr,
        mosaic=mosaic,
        mixup=mixup,
        cutmix=cutmix,
        copy_paste=copy_paste,
        erasing=erasing,
        **extra)
log.info("finished training %s", run_name)


# old
# degrees = 27.6169
# flipud = 0.25862
# fliplr = 0.35492
# model = YOLO("yolov3.yaml")
# batch = 256

# data_yaml_filename = f"objdetdata_{APPROACH}.yaml"
# run_name = f"train-yolov9s-12ch-{APPROACH}"
# epochs = 60
# patience = 20
# optimizer = "Adam"
# TUNED = os.path.join(project_dir, f"tune-yolov9s-12ch-{APPROACH}", "best_hyperparameters.yaml")
# degrees = 90.0
# nbs = 256
# run_name = sys.argv[4] if len(sys.argv) > 4 else f"train-yolov9s-12ch-{APPROACH}-sgd"
# epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30
# TUNED = os.path.join(project_dir, f"tune-yolov9s-12ch-{APPROACH}-sgd", "best_hyperparameters.yaml")
# lrf = tuned.get("lrf", 0.01)
# model.train(data=data_yaml_path, ..., lrf=lrf, ...)
