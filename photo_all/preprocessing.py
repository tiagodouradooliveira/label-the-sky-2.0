import numpy as np
from astropy.stats import sigma_clipped_stats

STATS_STRIDE = 7
SIGMA_CLIP = 3.0
SIGMA_ITERS = 5
BLACK_POINT = -2.0
WHITE_POINT = 2000.0
SOFTEN = 3.6
UINT8_MAX = 255.0


def field_band_stats(hdus, stride=STATS_STRIDE):
    n = len(hdus)
    sky = np.empty(n, dtype=np.float64)
    sig = np.empty(n, dtype=np.float64)
    for i in range(n):
        _, med, std = sigma_clipped_stats(hdus[i][::stride, ::stride],
                                          sigma=SIGMA_CLIP, maxiters=SIGMA_ITERS)
        sky[i], sig[i] = med, std
    return sky, sig


def detection_image(cube, sky, sig):
    d = (cube.astype(np.float32) - sky[:, None, None].astype(np.float32))
    d /= sig[:, None, None].astype(np.float32)
    return np.add.reduce(d * d)


def network_image_uint8(cube, sky, sigma_ref):
    d = (cube.astype(np.float32) - sky[:, None, None].astype(np.float32)) / np.float32(sigma_ref)
    num = np.arcsinh((d - BLACK_POINT) / SOFTEN)
    den = np.arcsinh((WHITE_POINT - BLACK_POINT) / SOFTEN)
    y = num / den
    np.clip(y, 0.0, 1.0, out=y)
    return (y * UINT8_MAX + 0.5).astype(np.uint8)


def dn_per_sigma(sigma_ref=1.0):
    lo = network_image_uint8(np.zeros((1, 1, 1)), np.zeros(1), sigma_ref)[0, 0, 0]
    hi = network_image_uint8(np.ones((1, 1, 1)), np.zeros(1), sigma_ref)[0, 0, 0]
    return int(hi) - int(lo)


def detection_zscore(cube, sky, sig):
    chi2 = detection_image(cube, sky, sig)
    n = float(len(cube))
    return (chi2 - n) / np.sqrt(2.0 * n)
