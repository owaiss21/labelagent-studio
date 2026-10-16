"""Pixel parity: Rust decode and resize vs OpenCV on the same images."""
import subprocess, sys
import numpy as np, cv2
BIN = sys.argv[1]
for img in sys.argv[2:]:
    out = subprocess.run([BIN, "dump-pre", img, "/tmp/pp"], capture_output=True, text=True).stdout.split(); w, h = int(out[0]), int(out[1])
    rs = np.fromfile("/tmp/pp.rgb", np.uint8).reshape(h, w, 3); rr = np.fromfile("/tmp/pp.resized", np.uint8).reshape(800, 1200, 3)
    cvimg = cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2RGB); cvr = cv2.resize(cvimg, (1200, 800), interpolation=cv2.INTER_LINEAR)
    d1 = np.abs(rs.astype(int) - cvimg.astype(int)); d2 = np.abs(rr.astype(int) - cvr.astype(int))
    r_from_mine = cv2.resize(rs, (1200, 800), interpolation=cv2.INTER_LINEAR); d3 = np.abs(rr.astype(int) - r_from_mine.astype(int))
    print(f"{img}: decode maxdiff={d1.max()} frac!=0={(d1>0).mean():.4f} | resize(rust vs cv2 on cv2-decoded) maxdiff={d2.max()} frac!=0={(d2>0).mean():.4f} | resize isolated (same input) maxdiff={d3.max()} frac!=0={(d3>0).mean():.4f}")
