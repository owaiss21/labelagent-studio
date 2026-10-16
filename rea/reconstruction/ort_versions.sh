#!/bin/sh
# Test whether the ONNX Runtime version explains the score gap. Runs base + float-resize on two images per version.
cd ~/r3a/work
for v in 1.22.0 1.20.1 1.19.2 1.18.1 1.17.3 1.16.3; do
  [ -d venv-$v ] || { python3 -m venv venv-$v && ./venv-$v/bin/pip -q install onnxruntime==$v numpy opencv-python-headless tokenizers 2>&1 | tail -1; }
  VARS=base,fresize ./venv-$v/bin/python dino_probe5.py groundingdino_swint_ogc_quant.onnx tokenizer.json \
    "000000000139.jpg|person.chair.tv|oracle-000000000139.json" "000000000632.jpg|bed.pillow.lamp.window|oracle-000000000632.json" 2>&1 | grep "^ort=" >> ortv.out
done
echo finished >> ortv.out
