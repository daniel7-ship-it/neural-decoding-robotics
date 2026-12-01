"""Portable packages containing validated weights and explicit input contracts."""
import json,hashlib,shutil
from pathlib import Path
import torch
from .human_rest_experiment import architecture

def export(checkpoint,destination):
 a=torch.load(checkpoint,weights_only=True,map_location='cpu');net=architecture();net.load_state_dict(a['weights']);c=a['configuration']
 if a['classes']!=['rest','left','right'] or len(c['channels'])!=64:raise ValueError('Unsupported model')
 out=Path(destination);out.mkdir(parents=True,exist_ok=False)
 shutil.copyfile(checkpoint,out/'weights.pt')
 m=dict(schema=1,architecture='human-rest-cnn-v1',parameters=sum(p.numel() for p in net.parameters()),configuration=c,classes=a['classes'],units='volts',sampling_hz=160,window_samples=320,stride_samples=16,gate=dict(threshold=.5),sha256=hashlib.sha256((out/'weights.pt').read_bytes()).hexdigest(),source_checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest())
 (out/'manifest.json').write_text(json.dumps(m,indent=2));return out

def load(folder):
 folder=Path(folder);m=json.loads((folder/'manifest.json').read_text());p=folder/'weights.pt'
 if m['schema']!=1 or m['architecture']!='human-rest-cnn-v1' or hashlib.sha256(p.read_bytes()).hexdigest()!=m['sha256']:raise ValueError('Invalid package identity')
 a=torch.load(p,weights_only=True,map_location='cpu');net=architecture();net.load_state_dict(a['weights'])
 if a['configuration']!=m['configuration'] or a['classes']!=m['classes'] or sum(p.numel() for p in net.parameters())!=m['parameters']:raise ValueError('Manifest differs from weights')
 return a,m
