"""Measured work progress; phase totals are explicit, never time-based estimates."""
import os,json,time,threading
from pathlib import Path
_lock=threading.Lock();_last={}


def report(done,total,unit='items',phase='work',force=False):
    if total<=0:return
    done=max(0,min(int(done),int(total)));now=time.monotonic();key=(os.environ.get('REALSG_PROGRESS_FILE'),phase,unit,total)
    with _lock:
        old=_last.get(key)
        if old and not force and done!=total and done!=0 and now-old[0]<2:return
        if old and old[1]==done and not force:return
        _last[key]=(now,done)
        path=os.environ.get('REALSG_PROGRESS_FILE')
        if not path:return
        row={'completed':done,'total':int(total),'unit':unit,'phase':phase,'percent':round(100*done/total,1)}
        with Path(path).open('a') as f:f.write(json.dumps(row)+'\n')


def bar(percent,width=20):
    n=int(max(0,min(100,percent))*width/100)
    return '['+'#'*n+'-'*(width-n)+']'
