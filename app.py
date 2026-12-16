from pathlib import Path
import math
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
from train import FEATURES
ROOT=Path(__file__).resolve().parent
app=FastAPI(title='MachineGuard AI',version='0.1.0')
class Reading(BaseModel):
    model_config=ConfigDict(extra='forbid')
    readings:dict[str,float]

def bundle():
    p=ROOT/'artifacts/model.joblib'
    if not p.exists(): raise HTTPException(503,'Train the model first with python train.py --demo or --data PATH')
    return joblib.load(p) # trusted local training artifact only

@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')
@app.get('/api/info')
def info():
    b=bundle(); return {'metrics':b['metrics'],'example':b['example'],'features':FEATURES}
@app.post('/api/predict')
def predict(payload:Reading):
    v=payload.readings
    if set(v)!=set(FEATURES) or not all(math.isfinite(x) for x in v.values()) or v.get('cycle',0)<1: raise HTTPException(422,'Provide every named feature with finite values and cycle >= 1')
    b=bundle(); x=pd.DataFrame([v],columns=FEATURES); p=max(0,float(b['model'].predict(x)[0])); score=float(b['anomaly'].decision_function(x)[0]); changes=[]
    # One-at-a-time baseline substitutions; sensitivity, not causal attribution.
    for f in FEATURES:
        if f=='cycle': continue
        copy=x.copy(); copy[f]=b['baseline'][f]; delta=max(0,float(b['model'].predict(copy)[0]))-p
        changes.append({'feature':f,'rul_change_if_baseline':round(delta,2)})
    return {'remaining_cycles':round(p,1),'risk':'high' if p<=30 else 'watch' if p<=60 else 'lower','outlier':score<0,'outlier_score':round(score,4),'sensitivities':sorted(changes,key=lambda z:abs(z['rul_change_if_baseline']),reverse=True)[:5],'source':b['metrics']['data_source'],'note':'Illustrative thresholds only; not for operational maintenance decisions.'}
