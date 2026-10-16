"""Our exporter vs the files the real app wrote from the same annotations: YOLO byte equality; COCO equality except the info/licenses block."""
import json, sys, os
app_yolo, my_yolo, app_coco, my_coco = sys.argv[1:5]
ok = 0; tot = 0
for f in sorted(os.listdir(app_yolo)):
    a = open(os.path.join(app_yolo, f), encoding="utf-8").read(); b = open(os.path.join(my_yolo, f), encoding="utf-8").read(); tot += 1
    same = a == b; ok += same; print(f, "IDENTICAL" if same else "DIFF")
    if not same: print(" app:", repr(a[:200])); print(" mine:", repr(b[:200]))
ca = json.load(open(app_coco)); cm = json.load(open(my_coco))
for k in ["categories", "images", "annotations"]:
    print("COCO", k, "IDENTICAL" if ca[k] == cm[k] else "DIFF")
    if ca[k] != cm[k]: print(" app:", json.dumps(ca[k])[:300]); print(" mine:", json.dumps(cm[k])[:300])
print(f"YOLO files identical: {ok}/{tot}")
