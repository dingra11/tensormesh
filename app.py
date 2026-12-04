import json, os, threading
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from engine import train

app=FastAPI(title='TensorMesh')
lock=threading.Lock()
state={'status':'idle','history':[]}
checkpoint=Path(os.environ.get('CHECKPOINT','data/checkpoint.json'))
class Job(BaseModel):
    workers:int=Field(3,ge=1,le=4)
    steps:int=Field(20,ge=1,le=100)
    backend:str='cpu'
    resume:bool=False

def run(job,initial):
    def record(row):
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        tmp=checkpoint.with_suffix('.tmp'); tmp.write_text(json.dumps(row)); os.replace(tmp,checkpoint)
        with lock: state['history'].append(row)
    try:
        result=train(job.workers,job.steps,job.backend,record,initial)
        with lock: state.update(status='complete',weights=result['weights'])
    except Exception as exc:
        with lock: state.update(status='failed',error=str(exc))

@app.get('/api/status')
def status():
    with lock: return json.loads(json.dumps(state))
@app.post('/api/train',status_code=202)
def start(job:Job):
    if job.backend not in ('cpu','cuda') or (job.backend=='cuda' and os.getenv('ENABLE_CUDA')!='1'):
        raise HTTPException(400,'CUDA requires ENABLE_CUDA=1 and compatible hardware')
    with lock:
        if state['status']=='running': raise HTTPException(409,'job already running')
        initial=None
        if job.resume:
            if not checkpoint.exists(): raise HTTPException(404,'checkpoint missing')
            initial=json.loads(checkpoint.read_text())['weights']
        state.clear();state.update(status='running',history=[],workers=job.workers,backend=job.backend)
        threading.Thread(target=run,args=(job,initial),daemon=True).start()
    return {'status':'running'}
app.mount('/',StaticFiles(directory=Path(__file__).parent/'web',html=True),name='web')
