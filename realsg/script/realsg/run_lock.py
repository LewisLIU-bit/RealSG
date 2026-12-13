"""Exclusive process-lifetime lock for one build directory, including paused jobs."""
import fcntl,json,os
from pathlib import Path


def acquire_build_lock(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    path=root/'.pipeline.lock';stream=path.open('a+')
    try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        stream.seek(0);holder=stream.read().strip();stream.close()
        raise RuntimeError('Another pipeline owns this output (possibly paused). Resume the existing shell job with fg; do not start a second build. Lock owner: '+holder) from None
    stream.seek(0);stream.truncate();stream.write(json.dumps({'pid':os.getpid(),'build':str(root.resolve())}));stream.flush()
    return stream
