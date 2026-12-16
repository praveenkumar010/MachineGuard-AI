"""Train a snapshot-based remaining useful life model on C-MAPSS FD001 or synthetic fixtures."""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
ROOT=Path(__file__).resolve().parent
FEATURES=['cycle','setting_1','setting_2','setting_3']+[f'sensor_{i}' for i in range(1,22)]

def load_data(path):
    data=pd.read_csv(path,sep=r'\s+',header=None)
    if data.shape[1]!=26: raise ValueError('Expected NASA C-MAPSS train file with 26 columns')
    data.columns=['unit']+FEATURES
    if data.isna().any().any(): raise ValueError('Missing readings')
    data['rul']=data.groupby('unit')['cycle'].transform('max')-data['cycle']
    return data

def fixture():
    rng=np.random.default_rng(42); rows=[]
    for unit in range(1,81):
        life=int(rng.integers(90,230)); offset=rng.normal(0,.12,21)
        for cycle in range(1,life+1):
            wear=cycle/life
            sensors=offset+np.linspace(-2,3,21)*wear+rng.normal(0,.08,21)
            rows.append([unit,cycle,*rng.normal(0,.02,3),*sensors,life-cycle])
    return pd.DataFrame(rows,columns=['unit']+FEATURES+['rul'])

def train(data,source,out):
    out.mkdir(parents=True,exist_ok=True)
    # Separate whole engines; use validation for model selection and test only once.
    tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=42).split(data,groups=data.unit))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=43).split(data.iloc[rest],groups=data.iloc[rest].unit))
    va,te=rest[a],rest[b]
    x=data[FEATURES]; y=data.rul
    models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)), 'hist_gradient_boosting':HistGradientBoostingRegressor(max_iter=100,random_state=42)}
    val={}
    for name,m in models.items():
        m.fit(x.iloc[tr],y.iloc[tr]); val[name]=float(mean_absolute_error(y.iloc[va],np.maximum(0,m.predict(x.iloc[va]))))
    name=min(val,key=val.get); model=models[name]; pred=np.maximum(0,model.predict(x.iloc[te]))
    train_data=data.iloc[tr]; early=train_data[train_data.cycle<=20]
    anomaly=IsolationForest(n_estimators=75,random_state=42,contamination=.05).fit(early[FEATURES])
    metrics={'data_source':source,'selected_model':name,'validation_mae_cycles':val,'test_mae_cycles':float(mean_absolute_error(y.iloc[te],pred)), 'test_rmse_cycles':float(np.sqrt(mean_squared_error(y.iloc[te],pred))),'test_baseline_mae_cycles':float(mean_absolute_error(y.iloc[te],np.full(len(te),y.iloc[tr].median()))),'train_engines':int(data.iloc[tr].unit.nunique()),'validation_engines':int(data.iloc[va].unit.nunique()),'test_engines':int(data.iloc[te].unit.nunique()),'rows':len(data),'anomaly_note':'Outlier detector fitted on first 20 cycles of training engines; not validated as a failure classifier.'}
    joblib.dump({'model':model,'anomaly':anomaly,'features':FEATURES,'baseline':early[FEATURES].median().to_dict(),'example':x.iloc[te[-30]].to_dict(),'metrics':metrics},out/'model.joblib',compress=3)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--data',type=Path); g.add_argument('--demo',action='store_true'); p.add_argument('--out',type=Path,default=ROOT/'artifacts'); a=p.parse_args()
    train(fixture() if a.demo else load_data(a.data),'synthetic demonstration' if a.demo else f'NASA C-MAPSS user-provided {a.data.name}',a.out)
