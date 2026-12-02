import os
import sys
import json
import time

import box_recipes
from config_loader import load_config, setup_logging

APPROACH = sys.argv[1] if len(sys.argv) > 1 else "photo_all"
FIELDS = sys.argv[2:]

log = setup_logging("get_data")

IMAGE_RELEASE = "idr6"


def field_files(field):
    return ["%s_%s.fits.fz" % (field, b) for b in box_recipes.BAND_FILES.values()] + ["%s_zp_info.json" % field]


def check_zp_info(path):
    zp = json.load(open(path))["zp_medians"]
    missing = [b for b in box_recipes.BAND_FILES if b.lower() not in zp]
    if missing:
        raise ValueError("zp_info lacks bands %s" % missing)


def main():
    t0 = time.time()
    paths = load_config(f"config/paths_{APPROACH}.json")
    if paths.get("deps_path"):
        sys.path.insert(0, paths["deps_path"])
    import splusdata
    log.info("start approach=%s splusdata=%s from %s", APPROACH, getattr(splusdata, "__version__", "?"), splusdata.__file__)
    auth = load_config(os.path.join(paths["config_path"], "auth.json"))
    out_dir = os.path.expanduser(paths["image_path"])
    os.makedirs(out_dir, exist_ok=True)
    fields = FIELDS or box_recipes.stripe82_fields()
    log.info("%d fields x %d bands + zp_info, release=%s, output %s", len(fields), len(box_recipes.BAND_FILES), IMAGE_RELEASE, out_dir)
    conn = coll = None
    done = skipped = failed = 0
    for fi, field in enumerate(fields, 1):
        tf = time.time()
        if field in box_recipes.DROP_FIELDS:
            log.info("field %d/%d %s is in DROP_FIELDS, skipped", fi, len(fields), field)
            continue
        missing = [n for n in field_files(field) if not os.path.exists(os.path.join(out_dir, n))]
        if not missing:
            skipped += 1
            log.info("field %d/%d %s complete on disk, skipped", fi, len(fields), field)
            continue
        log.info("field %d/%d %s: %d of 13 files to download", fi, len(fields), field, len(missing))
        tmp = None
        try:
            if conn is None:
                conn = splusdata.Core(auth["login"], auth["password"])
                coll = conn.get_collection_id_by_pattern(IMAGE_RELEASE)["id"]
                log.info("logged in to splus.cloud, collection %s id %s", IMAGE_RELEASE, coll)
            listing = {f["filename"]: f for f in conn.client.list_files(coll, filter_str=field + "_", limit=200)}
            absent = [n for n in missing if n not in listing]
            if absent:
                raise FileNotFoundError("not on the server: %s" % absent)
            for name in missing:
                entry = listing[name]
                dst = os.path.join(out_dir, name)
                tmp = dst + ".part%d" % os.getpid()
                tb = time.time()
                conn.client.download_file(entry["id"], output_path=tmp, timeout=300)
                size = os.path.getsize(tmp)
                if name.endswith(".fits.fz") and entry.get("file_size") and size != int(entry["file_size"]):
                    raise IOError("%s: got %d bytes, server lists %s" % (name, size, entry["file_size"]))
                if name.endswith("_zp_info.json"):
                    check_zp_info(tmp)
                os.replace(tmp, dst)
                tmp = None
                log.info("  %s %.1f MB in %.0fs", name, size / 1e6, time.time() - tb)
            done += 1
            log.info("field %d/%d %s done in %.0fs", fi, len(fields), field, time.time() - tf)
        except Exception:
            failed += 1
            log.exception("field %d/%d %s FAILED", fi, len(fields), field)
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
    log.info("finished in %.0fs: fields downloaded=%d complete-already=%d failed=%d", time.time() - t0, done, skipped, failed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()


# old
#                 if entry.get("file_size") and size != int(entry["file_size"]):
# import numpy as np
# import pandas as pd
# from astropy.io import fits
# from astropy.wcs import WCS
# from box_recipes import wcs_pixel_scale
# FINAL_SIZE = 9088
# IMAGE_RELEASE = "dr4"
# BANDS_TO_ZPS = {"g": "ZP_G", "J0515": "ZP_F515", "r": "ZP_R", "i": "ZP_I",
#                 "J0861": "ZP_F861", "z": "ZP_Z", "J0660": "ZP_F660", "u": "ZP_U",
#                 "J0378": "ZP_F378", "J0395": "ZP_F395", "J0410": "ZP_F410", "J0430": "ZP_F430"}
#
#
# def science_hdu(hdus):
#     return next(h for h in hdus if getattr(h, "data", None) is not None)
#
#
# def crop_and_calibrate(hdus, zp):
#     hdu = science_hdu(hdus)
#     cut = (hdu.data.shape[0] - FINAL_SIZE) // 2
#     img = hdu.data[cut:-cut, cut:-cut].astype(np.float32)
#     ps = wcs_pixel_scale(WCS(hdu.header))
#     img *= np.float32(10 ** (5 - 0.4 * zp) / ps ** 2)
#     return fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data=img, header=hdu.header)])
#
#
# def main():
#     t0 = time.time()
#     paths = load_config(f"config/paths_{APPROACH}.json")
#     if paths.get("deps_path"):
#         sys.path.insert(0, paths["deps_path"])
#     import splusdata
#     log.info("start approach=%s splusdata=%s from %s", APPROACH, getattr(splusdata, "__version__", "?"), splusdata.__file__)
#     auth = load_config(os.path.join(paths["config_path"], "auth.json"))
#     out_dir = os.path.expanduser(paths["objdet_scratch"])
#     os.makedirs(out_dir, exist_ok=True)
#     zps = pd.read_csv(paths["zps_path"]).set_index("Field")
#     fields = FIELDS or [f for f in zps.index.astype(str) if f.startswith("STRIPE82")]
#     log.info("%d fields x %d bands, release=%s, output %s", len(fields), len(BANDS_TO_ZPS), IMAGE_RELEASE, out_dir)
#     conn = None
#     done = skipped = failed = 0
#     for fi, field in enumerate(fields, 1):
#         tf = time.time()
#         log.info("field %d/%d %s start", fi, len(fields), field)
#         for bi, (band, zp_col) in enumerate(BANDS_TO_ZPS.items(), 1):
#             out = os.path.join(out_dir, "%s-%s.fits" % (field, band))
#             if os.path.exists(out):
#                 skipped += 1
#                 log.info("  %s %s (%d/12) exists, skipped", field, band, bi)
#                 continue
#             try:
#                 if conn is None:
#                     conn = splusdata.Core(auth["login"], auth["password"])
#                     log.info("logged in to splus.cloud")
#                 tb = time.time()
#                 hdus = conn.field_frame(field, zp_col[3:], data_release=IMAGE_RELEASE)
#                 td = time.time() - tb
#                 zp = float(zps.loc[field, zp_col])
#                 hdu = crop_and_calibrate(hdus, zp)
#                 hdu.writeto(out)
#                 done += 1
#                 d = hdu[1].data
#                 log.info("  %s %s (%d/12) written in %.0fs (download %.0fs) zp=%.4f shape=%s min=%.3g median=%.3g max=%.3g",
#                          field, band, bi, time.time() - tb, td, zp, d.shape, float(np.nanmin(d)), float(np.nanmedian(d[::16, ::16])), float(np.nanmax(d)))
#             except Exception:
#                 failed += 1
#                 log.exception("  %s %s (%d/12) FAILED", field, band, bi)
#         log.info("field %d/%d %s done in %.0fs | totals written=%d skipped=%d failed=%d", fi, len(fields), field, time.time() - tf, done, skipped, failed)
#     log.info("finished in %.0fs: written=%d skipped=%d failed=%d", time.time() - t0, done, skipped, failed)
