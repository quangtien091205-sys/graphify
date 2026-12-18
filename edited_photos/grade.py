"""Color grading + gentle skin brightening for event photos."""
import sys
import cv2
import numpy as np


def white_balance(img, strength=0.5, warmth=1.01):
    # White balance from near-neutral bright pixels (white shirts, walls),
    # then a touch of warmth so skin does not look cold.
    f = img.astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sel = (hsv[..., 1] < 40) & (hsv[..., 2] > 150) & (hsv[..., 2] < 250)
    if sel.sum() < 1000:
        sel = np.ones(sel.shape, bool)
    means = f[sel].mean(0)
    gains = 1 + strength * (means.mean() / means - 1)
    gains = gains * np.array([1 / warmth, 1.0, warmth])  # B, G, R
    return np.clip(f * gains, 0, 255)


def skin_mask(img_u8):
    ycc = cv2.cvtColor(img_u8, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s = hsv[..., 0], hsv[..., 1]
    m = ((cr > 136) & (cr < 175) & (cb > 80) & (cb < 128) &
         (y > 40) & ((h < 25) | (h > 170)) & (s > 30) & (s < 190))
    m = m.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), 3)
    return m


def tone_curve(L):
    # L in 0..1: lift shadows, soft S-curve, protect highlights
    L = L + 0.10 * L * (1 - L) ** 2 * 4          # shadow lift
    s = L * L * (3 - 2 * L)                      # smoothstep S-curve
    L = 0.82 * L + 0.18 * s
    return np.clip(L, 0, 1)


def grade(path_in, path_out):
    img = cv2.imread(path_in)
    wb = np.clip(white_balance(img), 0, 255).astype(np.uint8)
    mask = skin_mask(wb)

    lab = cv2.cvtColor(wb.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    L, a, b = lab[..., 0] / 100.0, lab[..., 1], lab[..., 2]

    # Local contrast (CLAHE), blended softly
    L8 = (L * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(L8) / 255.0
    L = 0.65 * L + 0.35 * clahe
    L = tone_curve(L)

    # Skin brightening: stronger for darker / tanned skin, capped
    target = 0.72
    lift = np.clip(target - L, 0, None) * 0.45
    L = L + mask * lift
    # Slightly reduce yellow/red cast on skin for a fresher tone
    a = a - mask * 1.5
    b = b - mask * 3.0

    # Vibrance (more on dull colors, less on skin)
    chroma = np.sqrt(a ** 2 + b ** 2)
    vib = 1 + 0.22 * (1 - np.clip(chroma / 60, 0, 1)) * (1 - 0.7 * mask)
    a, b = a * vib, b * vib

    lab = np.dstack([np.clip(L, 0, 1) * 100, a, b]).astype(np.float32)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    out = np.clip(out * 255, 0, 255).astype(np.uint8)

    # Light skin smoothing (bilateral on skin only)
    smooth = cv2.bilateralFilter(out, 7, 25, 7)
    m3 = (mask * 0.5)[..., None]
    out = (out * (1 - m3) + smooth * m3).astype(np.uint8)

    # Gentle sharpening
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    out = cv2.addWeighted(out, 1.35, blur, -0.35, 0)

    cv2.imwrite(path_out, out, [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    grade(sys.argv[1], sys.argv[2])
