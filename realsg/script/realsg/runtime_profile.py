"""Bounded, thread-safe wall-clock accounting; never infer network time from remote clocks."""
from __future__ import annotations
import atexit, contextlib, json, os, threading, time,uuid,datetime
from pathlib import Path
from collections import defaultdict

class RuntimeProfile:
    def __init__(self):
        self.started=time.perf_counter();self.totals=defaultdict(float);self.counts=defaultdict(int)
        self.lock=threading.Lock();self.root=None;self.attempt=uuid.uuid4().hex;self.last_flush=0
    def configure(self,root):
        root=Path(root);root.mkdir(parents=True,exist_ok=True)
        if self.root is None or not self.root.exists():
            self.root=root;self.started=time.perf_counter();self.totals.clear();self.counts.clear()
    def add(self,name,elapsed,**details):
        with self.lock:
            self.totals[name]+=elapsed;self.counts[name]+=1
            if self.root and self.root.exists():
                with (self.root/'runtime_events.jsonl').open('a') as f:
                    f.write(json.dumps({'attempt_id':self.attempt,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'category':name,'elapsed_s':elapsed,**details})+'\n')
    @contextlib.contextmanager
    def span(self,name,**details):
        start=time.perf_counter()
        try:yield
        finally:self.add(name,time.perf_counter()-start,**details)
    def flush(self):
        if self.root is None or not self.root.exists():return
        value={'schema':'runtime_accounting_v2','attempt_id':self.attempt,'process_elapsed_s':time.perf_counter()-self.started,
            'categories':{k:{'elapsed_s':v,'calls':self.counts[k]} for k,v in sorted(self.totals.items())},
            'timing':'monotonic local wall time; nested/parallel categories are not additive; remote durations separate'}
        p=self.root/'runtime_profile.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,p)
PROFILE=RuntimeProfile()
atexit.register(PROFILE.flush)

def timed(name):
    def decorate(function):
        from functools import wraps
        @wraps(function)
        def wrapped(*args,**kwargs):
            with PROFILE.span(name):return function(*args,**kwargs)
        return wrapped
    return decorate
