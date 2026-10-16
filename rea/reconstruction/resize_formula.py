"""Find the fixed-point arithmetic that reproduces cv2.resize(INTER_LINEAR) on uint8 RGB exactly (upscale 640x426 -> 1200x800)."""
import sys
import numpy as np, cv2
img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]; DW, DH = 1200, 800
ref = cv2.resize(img, (DW, DH), interpolation=cv2.INTER_LINEAR)
ONE = 2048
def coefs(d, s):
    sc = s / d; out = []
    for i in range(d):
        x = (i + 0.5) * sc - 0.5; x0 = int(np.floor(x)); f = np.float32(x - x0)
        if x0 < 0: x0, f = 0, np.float32(0)
        if x0 >= s - 1: x0, f = s - 1, np.float32(0)
        a1 = int(np.clip(np.rint(f * np.float32(ONE)), 0, ONE)); out.append((x0, min(x0 + 1, s - 1), ONE - a1, a1))
    return np.array(out)
xc, yc = coefs(DW, W), coefs(DH, H)
src = img.astype(np.int64)
hp = src[:, xc[:, 0], :] * xc[:, 2][None, :, None] + src[:, xc[:, 1], :] * xc[:, 3][None, :, None]   # H x DW x 3, scale 2048
def vert(shift_pre, rnd, shift_post, rows0, rows1, b0, b1):
    s0 = hp[rows0] >> shift_pre; s1 = hp[rows1] >> shift_pre
    return np.clip((s0 * b0[:, None, None] + s1 * b1[:, None, None] + rnd) >> shift_post, 0, 255).astype(np.uint8)
y0, y1, b0, b1 = yc[:, 0], yc[:, 1], yc[:, 2].astype(np.int64), yc[:, 3].astype(np.int64)
cands = {"full22": (0, 1 << 21, 22), "pre4_18": (4, 1 << 17, 18), "pre2_20": (2, 1 << 19, 20), "pre8_14": (8, 1 << 13, 14)}
for name, (sp, rnd, spost) in cands.items():
    r = vert(sp, rnd, spost, y0, y1, b0, b1); d = np.abs(r.astype(int) - ref.astype(int))
    print(f"{name:10s} maxdiff={d.max()} frac!=0={(d>0).mean():.5f}")
# horizontal-first with rounding, then vertical float
