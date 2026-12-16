"""Export the fitted sklearn models without Python runtime dependencies.
Private sklearn tree layout is pinned in requirements and tested for parity in CI.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

b=joblib.load("artifacts/model.joblib")
m=b["model"]
a=b["anomaly"]
def scalar(x): return x.item() if hasattr(x,"item") else x
if b["metrics"]["selected_model"]=="hist_gradient_boosting":
    reg={"kind":"hist","initial":float(m._baseline_prediction.ravel()[0]),"trees":[[[int(n["feature_idx"]),float(n["num_threshold"]),int(n["left"]),int(n["right"]),float(n["value"]),bool(n["is_leaf"])] for n in stage[0].nodes] for stage in m._predictors]}
else:
    scale=m.steps[0][1]; ridge=m.steps[1][1]
    reg={"kind":"ridge","mean":scale.mean_.tolist(),"scale":scale.scale_.tolist(),"coef":ridge.coef_.tolist(),"intercept":float(ridge.intercept_)}
trees=[]
for est,features in zip(a.estimators_,a.estimators_features_):
    t=est.tree_
    trees.append([[int(features[t.feature[i]]) if t.feature[i]>=0 else -1,float(t.threshold[i]),int(t.children_left[i]),int(t.children_right[i]),int(t.n_node_samples[i])] for i in range(t.node_count)])
data={"features":b["features"],"metrics":b["metrics"],"example":b["example"],"baseline":b["baseline"],"reg":reg,"iso":{"trees":trees,"offset":float(a.offset_),"max_samples":int(a.max_samples_)}}
out=Path("site");out.mkdir(exist_ok=True)
(out/"model.json").write_text(json.dumps(data,allow_nan=False,separators=(",",":")))
# Use benchmark sample plus controlled perturbations; no fabricated accuracy metrics.
rng=np.random.default_rng(9); original=np.array([b["example"][f] for f in b["features"]]); baseline=np.array([b["baseline"][f] for f in b["features"]]); rows=[original,baseline]
for _ in range(18):
    row=original+rng.normal(0,.08,len(original))*np.maximum(abs(original),1);row[0]=max(1,row[0]);rows.append(row)
frame=pd.DataFrame(rows,columns=b["features"]); expected=[{"x":x.tolist(),"rul":float(max(0,p)),"anomaly":float(s)} for x,p,s in zip(rows,m.predict(frame),a.decision_function(frame))]
Path("parity.json").write_text(json.dumps(expected,allow_nan=False))
