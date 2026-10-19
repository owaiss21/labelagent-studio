"""Rewrite ORT dynamic-quantised MatMulInteger blocks back to float MatMul with dequantised weights."""
import sys, collections, numpy as np, onnx
from onnx import numpy_helper, helper
src, dst = sys.argv[1:3]
m = onnx.load(src); g = m.graph
init = {i.name: i for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
cons = collections.defaultdict(list)
for n in g.node:
    for i in n.input: cons[i].append(n)
remove, add, newinit, skipped = set(), [], {}, 0
for n in list(g.node):
    if n.op_type != "MatMulInteger": continue
    dql = prod.get(n.input[0]); wq, wz = init.get(n.input[1]), init.get(n.input[3])
    cast = cons[n.output[0]]
    if not dql or dql.op_type != "DynamicQuantizeLinear" or wq is None or wz is None or len(cast) != 1 or cast[0].op_type != "Cast":
        skipped += 1; continue
    cast = cast[0]
    muls = cons[cast.output[0]]
    if len(muls) != 1 or muls[0].op_type != "Mul": skipped += 1; continue
    fm = muls[0]
    other = [i for i in fm.input if i != cast.output[0]]
    sm = prod.get(other[0]) if other else None
    if not sm or sm.op_type != "Mul": skipped += 1; continue
    wsname = [i for i in sm.input if i in init and i != dql.output[1]]
    if len(wsname) != 1 or dql.output[1] not in sm.input: skipped += 1; continue
    W = numpy_helper.to_array(wq).astype(np.float32); Z = numpy_helper.to_array(wz).astype(np.float32)
    S = numpy_helper.to_array(init[wsname[0]]).astype(np.float32)
    Wf = (W - Z) * S
    name = wq.name + "_fp32"
    newinit[name] = numpy_helper.from_array(Wf, name)
    add.append(helper.make_node("MatMul", [dql.input[0], name], [fm.output[0]], name=n.name + "_fp32"))
    remove |= {id(n), id(cast), id(fm), id(sm)}
    remove.add(("dql", dql.name))
nodes = [n for n in g.node if id(n) not in remove]
# drop DQL nodes no longer used
used = collections.Counter(i for n in nodes for i in n.input)
used.update(o.name for o in g.output)
nodes2 = []
for n in nodes:
    if n.op_type == "DynamicQuantizeLinear" and not any(used[o] for o in n.output): continue
    nodes2.append(n)
nodes2 += add
del g.node[:]; g.node.extend(nodes2)
# drop unused initializers, add new
used = set(i for n in g.node for i in n.input)
keep = [i for i in g.initializer if i.name in used]
del g.initializer[:]; g.initializer.extend(keep); g.initializer.extend(newinit.values())
onnx.save(m, dst)
print("converted", len(add), "skipped", skipped, "remaining MatMulInteger", sum(n.op_type=="MatMulInteger" for n in g.node), "DQL", sum(n.op_type=="DynamicQuantizeLinear" for n in g.node))
