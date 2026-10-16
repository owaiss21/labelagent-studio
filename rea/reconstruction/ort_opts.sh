#!/bin/sh
cd ~/r3a/work; rm -f opts.out
for o in disable basic extended all; do
  for t in 1 ""; do
    OPTLEVEL=$o THREADS=$t VARS=base ~/r3a/tools-venv/bin/python dino_probe6.py groundingdino_swint_ogc_quant.onnx tokenizer.json "000000000139.jpg|person.chair.tv|oracle-000000000139.json" 2>&1 | grep "^opt=" >> opts.out
  done
done
echo finished >> opts.out
