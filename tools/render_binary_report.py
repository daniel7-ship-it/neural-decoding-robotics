"""Deterministic final report from one presentation revision only."""
import sys
from pathlib import Path
v=Path(sys.argv[1]);body=(v/'report-body.md').read_text();text=body+'\n\n![Movement/rest tradeoff](movement-rest.png)\n\n![Participant changes](participant-changes.png)\n';(v/'report.md').write_text(text)
