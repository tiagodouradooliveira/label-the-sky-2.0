import os

import numpy as np
import pandas as pd

PIXEL_SCALE = 0.55
K = 3.5
K_EXTENDED = 2.5
SIDE_MIN_PX = 5.0
TILE_SIZE = 256
TILE_OVERLAP_TRAIN = 32
TILE_OVERLAP_EVAL = 0
SIDE_MAX_PX = TILE_SIZE - 1.0
MAG_FAINT = 21.5
MAG_SENTINEL = 99.0
S2N_MIN = 7.0
PSF_R50_RATIO = 0.6465
POINT_GATE = 1.2
MAG_BRIGHT = 13.0
BRIGHT_S2N_MIN = 100.0
MIN_POINT_SOURCES = 30
MATCH_ARCSEC = 1.0

CLASS_FILES = {"quasars": 0, "stars": 1, "galaxies": 2}

BAND_FILES = {"g": "G", "J0515": "F515", "r": "R", "i": "I", "J0861": "F861", "z": "Z",
              "J0660": "F660", "u": "U", "J0378": "F378", "J0395": "F395", "J0410": "F410", "J0430": "F430"}

DROP_FIELDS = {"STRIPE82-0004", "STRIPE82-0016", "STRIPE82-0146", "STRIPE82-0149"}


def stripe82_fields():
    return [f for f in ("STRIPE82-%04d" % i for i in range(1, 171)) if f not in DROP_FIELDS]

SPEC_COLUMNS = ["id", "ra", "dec", "field", "flux_radius_as_50_det", "flux_radius_as_90_det",
                "fwhm_n_det", "fwhm_pixels_det", "s2n_auto_det", "mag_auto_r"]

NORMALISED = ["ra", "dec", "class", "class_source", "r50_px", "r90_px", "s2n", "mag", "fwhm_n", "seeing_px"]


def load_spec_catalog(parquet_root, field_name):
    frames = []
    for stem, class_id in CLASS_FILES.items():
        for part in (0, 1):
            path = os.path.join(parquet_root,
                                "crossmatch_splus_concatenated_%s.parquet" % stem,
                                "part.%d.parquet" % part)
            if not os.path.isfile(path):
                continue
            df = pd.read_parquet(path, columns=SPEC_COLUMNS,
                                 filters=[("field", "==", field_name)])
            if len(df) == 0:
                continue
            df["class"] = class_id
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=SPEC_COLUMNS + ["class"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("id").reset_index(drop=True)


def _seeing_px(fwhm_px, fwhm_n):
    ok = np.isfinite(fwhm_px) & np.isfinite(fwhm_n) & (fwhm_px > 0) & (fwhm_n > 0)
    return float(np.median(fwhm_px[ok] / fwhm_n[ok])) if ok.any() else float("nan")


def normalise_spec(cat, pixel_scale):
    out = pd.DataFrame({
        "ra": cat["ra"].to_numpy(float),
        "dec": cat["dec"].to_numpy(float),
        "class": cat["class"].to_numpy(int),
        "class_source": "spec",
        "r50_px": cat["flux_radius_as_50_det"].to_numpy(float) / pixel_scale,
        "r90_px": cat["flux_radius_as_90_det"].to_numpy(float) / pixel_scale,
        "s2n": cat["s2n_auto_det"].to_numpy(float),
        "mag": cat["mag_auto_r"].to_numpy(float),
        "fwhm_n": cat["fwhm_n_det"].to_numpy(float),
    })
    out["seeing_px"] = _seeing_px(cat["fwhm_pixels_det"].to_numpy(float), out["fwhm_n"].to_numpy())
    return out[NORMALISED]


def normalise_photo(photo, spec_raw, pixel_scale):
    out = normalise_spec(photo, pixel_scale)
    out["class_source"] = "photo"
    if len(spec_raw):
        cls = dict(zip(spec_raw["id"], spec_raw["class"]))
        hit = photo["id"].map(cls)
        m = hit.notna().to_numpy()
        out.loc[m, "class"] = hit[m].astype(int).to_numpy()
        out.loc[m, "class_source"] = "spec"
    return out


def bright_artefact(photo):
    mag = photo["mag_auto_r"].to_numpy(float)
    s2n = photo["s2n_auto_det"].to_numpy(float)
    return np.isfinite(mag) & (mag <= MAG_BRIGHT) & ~(s2n >= BRIGHT_S2N_MIN)


def load_bright_stars(paths, field_name):
    photo = pd.read_parquet(os.path.join(paths["photo_catalog_path"], "%s.parquet" % field_name),
                            columns=["ra", "dec", "mag_auto_r", "s2n_auto_det"])
    mag = photo["mag_auto_r"].to_numpy(float)
    keep = np.isfinite(mag) & (mag <= MAG_BRIGHT) & ~bright_artefact(photo)
    return photo.loc[keep, ["ra", "dec", "mag_auto_r"]].reset_index(drop=True)


def field_median_r50_px(cat):
    r50 = cat["r50_px"].to_numpy(float)
    fn = cat["fwhm_n"].to_numpy(float)
    ok = np.isfinite(r50) & (r50 > 0) & np.isfinite(fn) & (fn > 0) & (fn < POINT_GATE)
    return float(np.median(r50[ok])) if ok.sum() >= MIN_POINT_SOURCES else float("nan")


def _fallback(cat):
    fb = field_median_r50_px(cat)
    if not np.isfinite(fb):
        seeing = float(cat["seeing_px"].iloc[0]) if len(cat) else float("nan")
        fb = PSF_R50_RATIO * seeing
    return fb


def _finish(cat, side):
    mag = cat["mag"].to_numpy(float)
    keep = np.isfinite(mag) & (mag < MAG_FAINT)
    return np.where(keep, np.clip(side, SIDE_MIN_PX, SIDE_MAX_PX), np.nan)


def k_per_object(cat):
    fn = cat["fwhm_n"].to_numpy(float)
    return np.where(np.isfinite(fn) & (fn >= POINT_GATE), K_EXTENDED, K)


def sides_simple(cat):
    r50 = cat["r50_px"].to_numpy(float)
    usable = np.isfinite(r50) & (r50 > 0)
    return _finish(cat, 2.0 * k_per_object(cat) * np.where(usable, r50, _fallback(cat)))


def sides_s2n_floor(cat):
    r50 = cat["r50_px"].to_numpy(float)
    s2n = cat["s2n"].to_numpy(float)
    usable = np.isfinite(r50) & (r50 > 0) & np.isfinite(s2n) & (s2n >= S2N_MIN)
    return _finish(cat, 2.0 * k_per_object(cat) * np.where(usable, r50, _fallback(cat)))


APPROACHES = {
    "spec": ("spec", sides_simple),
    "spec_s2n7": ("spec", sides_s2n_floor),
    "photo_all": ("photo", sides_simple),
}


def load_labels(paths, field_name, approach, pixel_scale=PIXEL_SCALE):
    catalog, recipe = APPROACHES[approach]
    spec_raw = load_spec_catalog(paths["catalog_path"], field_name)
    if catalog == "photo":
        photo = pd.read_parquet(os.path.join(paths["photo_catalog_path"], "%s.parquet" % field_name))
        photo = photo[~bright_artefact(photo)].reset_index(drop=True)
        cat = normalise_photo(photo, spec_raw, pixel_scale)
    else:
        cat = normalise_spec(spec_raw, pixel_scale)
    if len(cat) == 0:
        cat = cat.copy()
        cat["box_side_px"] = np.array([], dtype=float)
        return cat
    cat = cat.copy()
    cat["box_side_px"] = recipe(cat)
    return cat[np.isfinite(cat["box_side_px"].to_numpy(dtype=float))].reset_index(drop=True)


def tile_origins(img_size, tile_size, overlap):
    step = tile_size - overlap
    n = max(1, -(-(img_size - tile_size) // step) + 1)
    if n == 1:
        return [0]
    last = img_size - tile_size
    return [round(i * last / (n - 1)) for i in range(n)]


def wcs_pixel_scale(wcs_obj):
    from astropy.wcs.utils import proj_plane_pixel_scales
    return float(np.mean(proj_plane_pixel_scales(wcs_obj)) * 3600.0)


# old
# return _finish(cat, 2.0 * K * np.where(usable, r50, _fallback(cat)))
# def normalise_photo(photo, spec_norm):
#     mag = photo["r_auto"].to_numpy(float)
#     mag = np.where(mag >= MAG_SENTINEL, np.nan, mag)
#     out = pd.DataFrame({
#         "ra": photo["ra"].to_numpy(float),
#         "dec": photo["dec"].to_numpy(float),
#         "class": photo["class"].to_numpy(int),
#         "class_source": "photo",
#         "r50_px": photo["flux_radius_50"].to_numpy(float),
#         "r90_px": photo["flux_radius_90"].to_numpy(float),
#         "s2n": photo["s2n_det_auto"].to_numpy(float),
#         "mag": mag,
#         "fwhm_n": photo["fwhm_n"].to_numpy(float),
#     })
#     out["seeing_px"] = (_seeing_px(photo["fwhm"].to_numpy(float) * 3600.0 / PIXEL_SCALE, out["fwhm_n"].to_numpy())
#                         if "fwhm" in photo else float("nan"))
#     if len(spec_norm) and len(out):
#         from astropy.coordinates import SkyCoord
#         import astropy.units as u
#         cp = SkyCoord(out["ra"].to_numpy() * u.deg, out["dec"].to_numpy() * u.deg)
#         cs = SkyCoord(spec_norm["ra"].to_numpy() * u.deg, spec_norm["dec"].to_numpy() * u.deg)
#         idx, sep, _ = cp.match_to_catalog_sky(cs)
#         hit = sep.arcsec < MATCH_ARCSEC
#         out.loc[hit, "class"] = spec_norm["class"].to_numpy()[idx[hit]]
#         out.loc[hit, "class_source"] = "spec"
#     return out[NORMALISED]
