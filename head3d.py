"""3D-shaded head, neck & shoulders -> brightness grid for generate_profile.py.

A height field (z per pixel) is built from ellipsoids and gaussian bumps/dents
(nose, brows, eye sockets, lips, chin, ears), lit from the top-left with a
Lambert + rim term. The photo (optional) is multiplied in as albedo so hair,
eyes and brows keep your likeness. Units are crop pixels: 270 x 330.
"""
import numpy as np

W, H = 270, 330  # crop (85,0)-(355,330) of the 400px avatar
CROP = (85, 0, 355, 330)


def _g(X, Y, cx, cy, sx, sy, h):
    return h * np.exp(-(((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2) / 2)


def height_field():
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    z = np.zeros((H, W))
    sil = np.zeros((H, W), bool)

    # shoulders / chest (widest, flattest)
    d = ((X - 135) / 150) ** 2 + ((Y - 400) / 125) ** 2
    m = d < 1
    z = np.where(m, np.maximum(z, 72 * np.sqrt(np.clip(1 - d, 0, 1))), z); sil |= m

    # neck: cylinder, a bit left of centre (head is turned)
    d = ((X - 128) / 64) ** 2
    m = (d < 1) & (Y > 225)
    z = np.where(m, np.maximum(z, 62 * np.sqrt(np.clip(1 - d, 0, 1))), z); sil |= m

    # head ellipsoid
    d = ((X - 130) / 96) ** 2 + ((Y - 142) / 132) ** 2
    m = d < 1
    head = 100 * np.sqrt(np.clip(1 - d, 0, 1))
    z = np.where(m, np.maximum(z, head + 20), z); sil |= m

    # jaw taper: narrow the lower face so it isn't an egg
    jaw = (Y > 205) & (np.abs(X - 128) > 78 - (Y - 205) * 1.1)
    z = np.where(jaw & m, z - 30, z)

    # face features (centre line ~x=105 because the head is turned)
    z += _g(X, Y, 70, 142, 15, 9, -16) + _g(X, Y, 150, 144, 15, 9, -16)   # eye sockets
    z += _g(X, Y, 72, 120, 26, 6, 11) + _g(X, Y, 150, 122, 26, 6, 11)      # brow ridges
    z += _g(X, Y, 102, 150, 9, 30, 14)                                       # nose bridge
    z += _g(X, Y, 104, 183, 14, 12, 24)                                      # nose tip
    z += _g(X, Y, 80, 186, 8, 7, 6) + _g(X, Y, 128, 188, 8, 7, 6)           # nostrils wings
    z += _g(X, Y, 100, 212, 26, 5, 8) + _g(X, Y, 100, 222, 22, 5, 5)        # lips
    z += _g(X, Y, 100, 250, 26, 14, 10)                                      # chin
    z += _g(X, Y, 50, 185, 22, 22, 7) + _g(X, Y, 160, 185, 22, 22, 7)       # cheeks
    z += _g(X, Y, 34, 160, 9, 24, 14) + _g(X, Y, 226, 160, 9, 24, 14)       # ears
    z += _g(X, Y, 128, 22, 70, 22, 10)                                       # hair volume
    z -= _g(X, Y, 128, 270, 60, 18, 12) * (Y > 262)                          # under-jaw dip (neck recess)
    return z, sil


def shade(z, sil):
    gy, gx = np.gradient(z)
    n = np.dstack([-gx * 1.6, -gy * 1.6, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    light = np.array([-0.55, -0.55, 0.63]); light /= np.linalg.norm(light)
    lam = np.clip((n * light).sum(2), 0, 1)
    view_rim = (1 - n[:, :, 2]) ** 2
    s = 0.10 + 0.95 * lam + 0.25 * view_rim * (n[:, :, 0] < 0)
    # cast shadow of the jaw onto the neck
    s *= 1 - 0.45 * np.exp(-np.clip(np.arange(H)[:, None] - 252, 0, None) / 30.0) * (np.arange(H)[:, None] > 252)
    return np.clip(s, 0, 1)


def head_grid(photo_path, cols, rows, tex=0.55, gamma=0.85):
    from PIL import Image, ImageOps, ImageFilter
    z, sil = height_field()
    s = shade(z, sil)
    img = Image.open(photo_path).convert("L").crop(CROP)
    img = ImageOps.autocontrast(img, cutoff=2).filter(ImageFilter.GaussianBlur(1.5))
    tone = np.asarray(img, float) / 255.0
    albedo = (1 - tex) + tex * np.clip(tone / 0.65, 0, 1.4)   # photo darkens hair / eyes / brows
    out = np.clip(s * albedo, 0, 1) ** gamma
    out = np.where(sil, out, np.nan)
    # resample to character grid (area-average, ignoring background)
    big = Image.fromarray(np.nan_to_num(out * 255).astype(np.uint8)).resize((cols, rows), Image.Resampling.BOX)
    mask = Image.fromarray((sil * 255).astype(np.uint8)).resize((cols, rows), Image.Resampling.BOX)
    b, mk = np.asarray(big, float) / 255, np.asarray(mask, float) / 255
    grid = [[None if mk[y, x] < 0.5 else float(min(b[y, x] / max(mk[y, x], 1e-3), 1)) for x in range(cols)] for y in range(rows)]
    return grid


def photo_relief_grid(path, cols, rows, crop=(250, 0, 1750, 1834), relief=0.55, blur=0.006,
                      strength=5.0, gamma=0.8, bg_thresh=112):
    """Real silhouette (plain background removed) + bas-relief shading from the photo itself.

    The blurred luminance is treated as a height map (brighter = nearer to the light),
    lit from the top-left, then mixed with the photo tone so eyes/brows/hair stay dark.
    """
    from PIL import Image, ImageFilter, ImageOps
    img = Image.open(path).convert("RGB").crop(crop)
    L = img.convert("L")
    a = np.asarray(L, float)
    sat = np.asarray(img.convert("HSV"), float)[:, :, 1]
    # subject = clearly darker than the grey wall, or coloured (skin); then clean the mask
    m = Image.fromarray((((a < bg_thresh) | (sat > 70)) * 255).astype(np.uint8))
    k = max(3, int(img.width * 0.012)) | 1
    m = m.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k * 2 - 1)).filter(ImageFilter.MaxFilter(k))
    m = m.filter(ImageFilter.GaussianBlur(img.width * 0.004))
    sil = np.asarray(m, float) > 127

    tone = np.asarray(ImageOps.autocontrast(L, cutoff=1), float) / 255.0
    sig = img.width * blur
    height = np.asarray(L.filter(ImageFilter.GaussianBlur(sig)), float) / 255.0
    gy, gx = np.gradient(height * img.width * 0.12)
    n = np.dstack([-gx * strength, -gy * strength, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    light = np.array([-0.5, -0.6, 0.62]); light /= np.linalg.norm(light)
    lam = np.clip((n * light).sum(2), 0, 1)

    t_in = tone[sil]
    lo, hi = np.percentile(t_in, 2), np.percentile(t_in, 98)
    tn = np.clip((tone - lo) / (hi - lo + 1e-6), 0, 1) ** 0.6   # lift the dark skin
    lam0 = float(light[2])  # value of a flat, un-tilted surface
    out = np.clip(tn ** 0.7 + relief * 2.4 * (lam - lam0), 0, 1) ** gamma

    big = Image.fromarray((out * 255).astype(np.uint8)).resize((cols, rows), Image.Resampling.BOX)
    mask = Image.fromarray((sil * 255).astype(np.uint8)).resize((cols, rows), Image.Resampling.BOX)
    b, mk = np.asarray(big, float) / 255, np.asarray(mask, float) / 255
    return [[None if mk[y, x] < 0.5 else float(b[y, x]) for x in range(cols)] for y in range(rows)]
