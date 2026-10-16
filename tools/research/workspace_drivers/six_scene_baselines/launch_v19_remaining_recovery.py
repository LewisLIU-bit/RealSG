"""Isolate remaining 008/010 recovery while preserving the already running 005 constructor."""
import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
source=ROOT/'continue_v19_causal_upstream_recovery.py'
target=ROOT/'continue_v19_remaining_cache_recovery.py'
assert not target.exists()
value=source.read_text()
changes={
    "SERVICE=WORK/'six_scene_runtime/v19_upstream_transient_recovery'":"SERVICE=WORK/'six_scene_runtime/v19_remaining_cache_recovery'",
    'SCENES=frozen.SCENES':"SCENES=('ai_008_005','ai_010_003') # 005 already dispatched, never duplicate",
    'len(jobs)==3':'len(jobs)==len(SCENES)',
}
for old,new in changes.items():
    assert value.count(old)==1
    value=value.replace(old,new)
compile(value,str(target),'exec');target.write_text(value)
(ROOT/'remaining_recovery_scope_binding.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    generated_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),reason='The initial transient list was cleared while consuming completed005 before reaching008. Remaining-only service begins at008; existing005 constructor continues.',
    scope=['ai_008_005','ai_010_003'],algorithm_and_requests_unchanged=True),indent=2)+'\n')
raise SystemExit(subprocess.call([sys.executable,'-u',str(target)]))
