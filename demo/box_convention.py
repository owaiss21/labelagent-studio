import json, sys, statistics as st
from pathlib import Path
S={Path(s["filepath"]).stem:s for s in json.load(open("hardhat/samples.json"))["samples"]}
def iou(a,b):
    iw=max(0,min(a[2],b[2])-max(a[0],b[0])); ih=max(0,min(a[3],b[3])-max(a[1],b[1])); i=iw*ih
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
dw=[];dh=[];dx=[];dy=[];ious=[]
for f in Path("run2/yolo").glob("*.txt"):
    gt=[[d["bounding_box"][0],d["bounding_box"][1],d["bounding_box"][0]+d["bounding_box"][2],d["bounding_box"][1]+d["bounding_box"][3]] for d in S[f.stem]["ground_truth"]["detections"] if d["label"]=="helmet"]
    for l in f.read_text().split("\n"):
        if not l.strip(): continue
        c,x,y,w,h=map(float,l.split()); p=[x-w/2,y-h/2,x+w/2,y+h/2]
        if not gt: continue
        j=max(range(len(gt)),key=lambda k:iou(p,gt[k]))
        if iou(p,gt[j])>=0.3:
            g=gt[j]; gw=g[2]-g[0]; gh=g[3]-g[1]
            dw.append(w/gw); dh.append(h/gh); dx.append(((x)-(g[0]+g[2])/2)/gw); dy.append((y-(g[1]+g[3])/2)/gh); ious.append(iou(p,g))
print("n",len(dw),"median w ratio",round(st.median(dw),3),"h ratio",round(st.median(dh),3),"dx/gw",round(st.median(dx),3),"dy/gh",round(st.median(dy),3),"median iou",round(st.median(ious),3))
