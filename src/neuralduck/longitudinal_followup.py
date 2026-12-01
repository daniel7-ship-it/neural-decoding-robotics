"""Predeclared fixed-policy forward/backward/stop physics check."""
import json,uuid
import numpy as np
from .demo import ROOT,RESEARCH
from .microduck import create_simulation,MicroduckPolicy

def main():
 out=ROOT/'artifacts/longitudinal-followup'/uuid.uuid4().hex;out.mkdir(parents=True)
 protocol=dict(speeds=[0,.15,-.15,.3,-.3],repetitions=3,settle_seconds=2,movement_seconds=6,stop_seconds=3,fall='trunk height<0.10m or local upright cosine<0.5',direction='mean last4s body velocity sign and magnitude>=.01m/s',stop='mean last1s absolute forward velocity<=.02m/s',starting_pose='default plus yaw0,0.1,-0.1rad')
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));rows=[]
 for speed in protocol['speeds']:
  for yaw in [0,.1,-.1]:
   m,d,b=create_simulation(RESEARCH/'src/mjlab_microduck/robot/microduck/scene.xml');r=MicroduckPolicy(m,d,b,ROOT/'models/velstand.onnx');r.reset();adr=int(m.jnt_qposadr[r.free]);d.qpos[adr+3:adr+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
   import mujoco
   mujoco.mj_forward(m,d)
   velocities=[];heights=[];upright=[];positions=[]
   for tick in range(550):
    cmd=speed if 100<=tick<400 else 0;r.step((cmd,0,0));velocities.append(r.body_velocity()[0]);heights.append(float(d.xpos[r.trunk,2]));upright.append(float(d.xmat[r.trunk].reshape(3,3)[2,2]));positions.append(d.xpos[r.trunk].copy().tolist())
   fall=bool(min(heights)<.10 or min(upright)<.5);v=float(np.mean(velocities[200:400]));stop=float(np.mean(np.abs(velocities[500:])))
   row=dict(speed=speed,yaw=yaw,mean_body_velocity=v,displacement_world=(np.array(positions[399])-positions[99]).tolist(),minimum_height=min(heights),minimum_upright=min(upright),fall=fall,stop_velocity=stop,direction_pass=bool(abs(v)<.02 if speed==0 else np.sign(v)==np.sign(speed) and abs(v)>=.01),stop_pass=stop<=.02);rows.append(row);print(row,flush=True)
 (out/'results.json').write_text(json.dumps(rows,indent=2));(ROOT/'artifacts/longitudinal-followup-current.txt').write_text(str(out.relative_to(ROOT)))
if __name__=='__main__':main()
