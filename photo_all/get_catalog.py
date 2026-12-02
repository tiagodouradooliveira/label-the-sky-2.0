import os
import sys

import pandas as pd

from config_loader import load_config, setup_logging

APPROACH = sys.argv[1] if len(sys.argv) > 1 else "photo_all"
FIELDS = sys.argv[2:]

log = setup_logging("get_catalog")

COLUMNS = ("d.id, d.ra, d.dec, d.field, d.flux_radius_as_50_det, d.flux_radius_as_90_det, d.fwhm_n_det, "
           "d.fwhm_pixels_det, d.s2n_auto_det, d.mag_auto_r, s.class, s.prob_qso, s.prob_star, s.prob_gal")


def stripe82_fields(zps_path):
    z = pd.read_csv(zps_path)
    return [f for f in z["Field"].astype(str) if f.startswith("STRIPE82")]


def fetch(conn, field):
    q = ("SELECT %s FROM idr6.idr6 AS d LEFT JOIN idr6.vac_sqg_v2 AS s ON s.id = d.id "
         "WHERE d.field = '%s'" % (COLUMNS, field))
    return conn.query(q, lang="adql")


def main():
    paths = load_config(f"config/paths_{APPROACH}.json")
    out_dir = os.path.expanduser(paths["photo_catalog_path"])
    os.makedirs(out_dir, exist_ok=True)
    if paths.get("deps_path"):
        sys.path.insert(0, paths["deps_path"])
    import splusdata
    auth = load_config(os.path.join(paths["config_path"], "auth.json"))
    conn = None
    fields = FIELDS or stripe82_fields(paths["zps_path"])
    log.info("start approach=%s, %d fields, output %s", APPROACH, len(fields), out_dir)
    for i, field in enumerate(fields, 1):
        out = os.path.join(out_dir, "%s.parquet" % field)
        if os.path.exists(out):
            log.info("field %d/%d %s exists, skipped", i, len(fields), field)
            continue
        try:
            if conn is None:
                conn = splusdata.Core(auth["login"], auth["password"])
                log.info("logged in to splus.cloud")
            df = fetch(conn, field)
            tmp = "%s.part%d" % (out, os.getpid())
            df.to_parquet(tmp, index=False)
            os.replace(tmp, out)
            log.info("field %d/%d %s: %d sources, class counts %s", i, len(fields), field, len(df),
                     df["class"].value_counts().sort_index().to_dict() if "class" in df else "n/a")
        except Exception:
            log.exception("field %d/%d %s FAILED", i, len(fields), field)
    log.info("finished")


if __name__ == "__main__":
    main()


# old
# from dl import queryClient as qc
# RADIUS_DEG = 1.0
# COLUMNS = ("d.ra, d.dec, d.flux_radius_50, d.flux_radius_90, d.s2n_det_auto, d.r_auto, "
#            "d.fwhm, d.fwhm_n, s.class, s.prob_qso, s.prob_star, s.prob_gal")
#
#
# def stripe82_fields(zps_path):
#     z = pd.read_csv(zps_path)
#     z = z[z["Field"].astype(str).str.startswith("STRIPE82")]
#     return z.set_index("Field")[["RA_d", "DEC_d"]]
#
#
# def fetch(ra, dec):
#     q = ("SELECT %s FROM splus_dr4.dual d JOIN splus_dr4.sqg s ON s.id = d.id "
#          "WHERE q3c_radial_query(d.ra, d.dec, %.8f, %.8f, %.4f)" % (COLUMNS, ra, dec, RADIUS_DEG))
#     return qc.query(sql=q, fmt="pandas")
