"""Summarize the saved transition experiment without rerunning physics."""
import csv
import json
from .demo import ROOT

def main():
 out=ROOT/(ROOT/'artifacts/transition-sequence-current.txt').read_text().strip()
 protocol=json.loads((out/'protocol.json').read_text());scores=json.loads((out/'assessment.json').read_text())
 with (out/'per-seed.csv').open('w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['seed','passed','failed_checks','forward_command_stop_s','forward_physical_stop_s','backward_command_stop_s','backward_physical_stop_s'])
  for seed,result in zip(protocol['noise_seeds'],scores):
   stops=result['stops'];writer.writerow([seed,result['pass_all'],','.join(k for k,v in result['checks'].items() if not v),stops['rest_after_forward']['command_delay_seconds'],stops['rest_after_forward']['physical_delay_seconds'],stops['rest_after_backward']['command_delay_seconds'],stops['rest_after_backward']['physical_delay_seconds']])
 print(out/'per-seed.csv')
if __name__=='__main__':main()
