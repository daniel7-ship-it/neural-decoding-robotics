"""Run fast verification tests and preserve a machine-readable outcome."""
import json,subprocess,sys
from pathlib import Path
out=Path(sys.argv[1]);out.parent.mkdir(parents=True,exist_ok=True);results=[]
for pattern in ['test_required_inputs.py','test_job_runner.py','test_binary_aggregate.py','test_binary_metrics.py','test_probability_gate.py']:
 r=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p',pattern],capture_output=True,text=True);results.append(dict(pattern=pattern,returncode=r.returncode,output=r.stdout+r.stderr))
out.write_text(json.dumps(results,indent=2));sys.exit(int(any(r['returncode'] for r in results)))
