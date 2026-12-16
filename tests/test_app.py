from fastapi.testclient import TestClient
from app import app
from train import FEATURES,fixture
from sklearn.model_selection import GroupShuffleSplit
c=TestClient(app)
def test_home_and_docs():
    assert c.get('/').status_code==200
    assert 'MachineGuard AI' in c.get('/').text
    assert c.get('/openapi.json').status_code==200

def test_prediction():
    d=c.get('/api/info').json(); r=c.post('/api/predict',json={'readings':d['example']}); assert r.status_code==200
    p=r.json(); assert p['remaining_cycles']>=0 and len(p['sensitivities'])==5 and p['source']==d['metrics']['data_source']

def test_invalid_inputs():
    assert c.post('/api/predict',json={'readings':{}}).status_code==422
    d=c.get('/api/info').json()['example']; d['cycle']=0; assert c.post('/api/predict',json={'readings':d}).status_code==422

def test_group_isolation_and_labels():
    d=fixture(); tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=42).split(d,groups=d.unit))
    assert not set(d.iloc[tr].unit)&set(d.iloc[te].unit)
    assert (d.groupby('unit').rul.min()==0).all()
    assert set(FEATURES).isdisjoint({'unit','rul'})
