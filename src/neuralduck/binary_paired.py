import argparse,csv,json,numpy as np
from . import human_rest_experiment as h

def main():
 p=argparse.ArgumentParser();p.add_argument('experiment');a=p.parse_args();out=h.ROOT/a.experiment;v=h.ROOT/(out/'verification-current.txt').read_text();rows=json.loads((v/'corrected-results.json').read_text());paired=[]
 for phase in ['validation','evaluation']:
  for subject in range(2,7):
   values={}
   for method in ['reference','binary_cnn','binary_lda']:
    selected=[r for r in rows if r['phase']==phase and r['subject']==subject and r['method']==method];flat=[]
    for r in selected:
     f={k:val for k,val in r['score']['command'].items() if isinstance(val,(int,float))};f.update(binary_balanced_accuracy=r['binary_corrected']['balanced_accuracy'],rest_recall=r['binary_corrected']['recall'][0],movement_recall=r['binary_corrected']['recall'][1],command_balanced_accuracy=r['score']['classification']['balanced_accuracy']);flat.append(f)
    values[method]={k:float(np.mean([f[k] for f in flat])) for k in flat[0]}
   for method in values:
    for metric,value in values[method].items():paired.append(dict(phase=phase,subject=subject,method=method,metric=metric,value=value,difference_from_reference=value-values['reference'][metric] if metric in values['reference'] else None))
 h.write_json(v/'paired.json',paired)
 with (v/'paired.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
 print('Paired rows',len(paired))
if __name__=='__main__':main()
