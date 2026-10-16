"""Bind the not-yet-started child constructor to workspace imports and service paths."""
import hashlib,json
from pathlib import Path
WORK=Path(__file__).resolve().parent
source=WORK/'continue_v19_causal_upstream_recovery.py'
target=WORK/'six_scene_runtime/v19_verified_budget_recovery/frozen_constructor_worker.py'
assert not target.exists()
text=source.read_text();prefix='import sys\nfrom pathlib import Path\nsys.path.insert(0,'+repr(str(WORK))+')\n'
assert text.count('WORK=Path(__file__).resolve().parent')==1
assert text.count("SERVICE=WORK/'six_scene_runtime/v19_upstream_transient_recovery'")==1
text=text.replace('WORK=Path(__file__).resolve().parent','WORK=Path('+repr(str(WORK))+')')
text=text.replace("SERVICE=WORK/'six_scene_runtime/v19_upstream_transient_recovery'","SERVICE=WORK/'six_scene_runtime/v19_verified_budget_recovery'")
compile(prefix+text,str(target),'exec');target.write_text(prefix+text)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(target.parent/'constructor_binding.json').write_text(json.dumps(dict(complete=True,source_sha256=sha(source),worker_sha256=sha(target),
    running_supervisor_unchanged=True,child_not_started_at_binding=True,construction_algorithm_unchanged=True,
    change='Explicit workspace import root and new receipt directory for a copied child constructor; no cache/model/GT changes'),indent=2)+'\n')
print(json.dumps(dict(complete=True,worker_sha256=sha(target))))
