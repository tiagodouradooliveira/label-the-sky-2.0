import os
import sys
import json
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy import units

import box_recipes
from config_loader import load_config, setup_logging

log = setup_logging("build_spec_idr6")

SRC = load_config("config/paths_photo_all.json")
DST = load_config("config/paths_spec_idr6.json")
ONLY = set(sys.argv[1:])
S2N_MIN_LABEL = 3.0
IMG_SIZE = 9088
OFFSET = (11000 - IMG_SIZE) // 2
TILE = box_recipes.TILE_SIZE
SPLITS = {"train": box_recipes.TILE_OVERLAP_TRAIN, "val": box_recipes.TILE_OVERLAP_EVAL, "test": box_recipes.TILE_OVERLAP_EVAL}
WORKERS = 8
ROUND_EDGE = 1e-6


def pix2coord(wcs_obj, coords):
    coord = wcs_obj.pixel_to_world(coords[0], coords[1])
    return round(coord.ra.value, 6), round(coord.dec.value, 6)


def coord2pix(wcs_obj, coords):
    coords_t = SkyCoord(ra=coords[0] * units.degree, dec=coords[1] * units.degree)
    pixels = wcs_obj.world_to_pixel(coords_t)
    return int(np.round(pixels[0])), int(np.round(pixels[1]))


def in_tile(df, p1, p2):
    ra = (df.ra > p1[0]) & (df.ra < p2[0]) if p1[0] <= p2[0] else (df.ra > p1[0]) | (df.ra < p2[0])
    return df[ra & (df.dec > p1[1]) & (df.dec < p2[1])]


def format_label(coordinate, tile_x0, tile_y0, obj, tile_size):
    X, Y = coordinate[0] - tile_x0, coordinate[1] - tile_y0
    x_norm = X / tile_size
    y_norm = Y / tile_size
    obj_size_norm = obj.box_side_px / tile_size
    obj_size_norm = 0.9999 if obj_size_norm >= 1.0 else obj_size_norm
    return f"{obj['class']} {x_norm} {y_norm} {obj_size_norm} {obj_size_norm}\n"


def pixel_coords(wcs_obj, objs):
    px, py = wcs_obj.world_to_pixel(SkyCoord(ra=objs["ra"].to_numpy(float) * units.degree, dec=objs["dec"].to_numpy(float) * units.degree))
    out = np.column_stack([np.round(px), np.round(py)]).astype(np.int64)
    edge = (np.abs(px % 1.0 - 0.5) < ROUND_EDGE) | (np.abs(py % 1.0 - 0.5) < ROUND_EDGE)
    for i in np.flatnonzero(edge):
        out[i] = coord2pix(wcs_obj, (objs["ra"].iloc[i], objs["dec"].iloc[i]))
    return out, int(edge.sum())


def tile_lines(wcs_obj, objs, pix, ox, oy):
    x_1, x_2 = ox + OFFSET, ox + TILE + OFFSET
    y_1, y_2 = oy + OFFSET, oy + TILE + OFFSET
    p1 = pix2coord(wcs_obj, (np.max([x_1, x_2]), np.min([y_1, y_2])))
    p2 = pix2coord(wcs_obj, (np.min([x_1, x_2]), np.max([y_1, y_2])))
    out = []
    for idx, obj in in_tile(objs, p1, p2).iterrows():
        X, Y = int(pix[idx][0]) - OFFSET, int(pix[idx][1]) - OFFSET
        if X >= IMG_SIZE or Y >= IMG_SIZE or X < 0 or Y < 0:
            continue
        out.append((format_label((X, Y), x_1 - OFFSET, y_1 - OFFSET, obj, TILE), obj.class_source))
    return out


def written_tiles(split):
    tiles = defaultdict(set)
    for n in os.listdir(SRC[f"{split}_img_path"]):
        if n.endswith(".tiff"):
            stem = n[:-5]
            ix, iy = stem[14:].split("-")
            tiles[stem[:13]].add((int(ix), int(iy)))
    return tiles


def link(src, dst):
    if os.path.exists(dst):
        if os.stat(dst).st_ino == os.stat(src).st_ino:
            return
        raise FileExistsError(dst)
    os.link(src, dst)


def write_atomic(path, text):
    with open(path + ".part", "w") as fh:
        fh.write(text)
    os.replace(path + ".part", path)


def build_field(job):
    split, field, field_tiles = job
    tf = time.time()
    origins = box_recipes.tile_origins(IMG_SIZE, TILE, SPLITS[split])
    with fits.open(os.path.join(SRC["image_path"], "%s_%s.fits.fz" % (field, box_recipes.BAND_FILES["g"]))) as hl:
        wcs_obj = WCS(hl[1].header)
    objs = box_recipes.load_labels(SRC, field, "photo_all", box_recipes.wcs_pixel_scale(wcs_obj))
    objs = objs[objs["s2n"] >= S2N_MIN_LABEL].reset_index(drop=True)
    pix, n_edge = pixel_coords(wcs_obj, objs)
    stats = defaultdict(int)
    stats["rounding_edge_objects"] = n_edge
    cls_counts = defaultdict(int)
    mismatched, ign_stems, ign_counts, ign_boxes = [], [], [], []
    for ix, iy in sorted(field_tiles):
        stem = "%s-%d-%d" % (field, ix, iy)
        lines = tile_lines(wcs_obj, objs, pix, origins[ix], origins[iy])
        stats["photo_tiles"] += 1
        if "".join(l for l, _ in lines) != open(os.path.join(SRC[f"{split}_label_path"], stem + ".txt")).read():
            mismatched.append(stem)
            continue
        spec_lines = [l for l, src in lines if src == "spec"]
        other = [l for l, src in lines if src != "spec"]
        stats["photo_labels"] += len(lines)
        if not spec_lines:
            stats["dropped_no_spec_label"] += 1
            continue
        link(os.path.join(SRC[f"{split}_img_path"], stem + ".tiff"), os.path.join(DST[f"{split}_img_path"], stem + ".tiff"))
        write_atomic(os.path.join(DST[f"{split}_label_path"], stem + ".txt"), "".join(spec_lines))
        stats["spec_tiles"] += 1
        stats["spec_labels"] += len(spec_lines)
        stats["ignore_boxes"] += len(other)
        for l in spec_lines:
            cls_counts[int(l.split()[0])] += 1
        if other:
            ign_stems.append(stem)
            ign_counts.append(len(other))
            ign_boxes.append(np.array([[float(v) for v in l.split()] for l in other], dtype=np.float32))
    return split, field, dict(stats), dict(cls_counts), mismatched, ign_stems, ign_counts, ign_boxes, time.time() - tf


def main():
    t0 = time.time()
    for split in SPLITS:
        os.makedirs(DST[f"{split}_img_path"], exist_ok=True)
        os.makedirs(DST[f"{split}_label_path"], exist_ok=True)
    manifest = {"source": SRC["data_path"], "dest": DST["data_path"], "s2n_min_label": S2N_MIN_LABEL, "splits": {}}
    jobs = []
    for split in SPLITS:
        tiles = written_tiles(split)
        jobs += [(split, f, tiles[f]) for f in sorted(tiles) if not ONLY or f in ONLY]
    agg = {s: {"fields": 0, "stats": defaultdict(int), "cls": defaultdict(int), "mismatched": [], "stems": [], "counts": [], "boxes": []}
           for s in SPLITS}
    with Pool(WORKERS) as pool:
        for i, (split, field, stats, cls_counts, mismatched, stems, counts, boxes, sec) in enumerate(pool.imap_unordered(build_field, jobs), 1):
            a = agg[split]
            a["fields"] += 1
            for k, v in stats.items():
                a["stats"][k] += v
            for k, v in cls_counts.items():
                a["cls"][k] += v
            a["mismatched"] += mismatched
            a["stems"] += stems
            a["counts"] += counts
            a["boxes"] += boxes
            log.info("%d/%d %s %s: %d photo_all tiles, %d spec tiles, %d mismatched, %d rounding-edge objects, %.1fs",
                     i, len(jobs), split, field, stats.get("photo_tiles", 0), stats.get("spec_tiles", 0), len(mismatched),
                     stats.get("rounding_edge_objects", 0), sec)
    for split, a in agg.items():
        boxes = np.concatenate(a["boxes"]) if a["boxes"] else np.zeros((0, 5), np.float32)
        part = os.path.join(DST["data_path"], f"ignore_{split}.part.npz")
        np.savez(part, stems=np.array(a["stems"]), counts=np.array(a["counts"], dtype=np.int64), boxes=boxes)
        os.replace(part, os.path.join(DST["data_path"], f"ignore_{split}.npz"))
        manifest["splits"][split] = {"fields": a["fields"], **a["stats"], "spec_labels_by_class": {int(k): v for k, v in sorted(a["cls"].items())},
                                     "mismatched_tiles": len(a["mismatched"]), "mismatched_examples": sorted(a["mismatched"])[:20]}
        log.info("%s done: %s", split, manifest["splits"][split])
    manifest["seconds"] = round(time.time() - t0)
    write_atomic(os.path.join(DST["data_path"], "manifest%s.json" % ("_partial" if ONLY else "")), json.dumps(manifest, indent=1))
    log.info("finished in %ds", manifest["seconds"])


if __name__ == "__main__":
    main()
