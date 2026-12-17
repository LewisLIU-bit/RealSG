"""Bounded dependency scheduling with per-stage cancellation and resource gates."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from threading import Lock
import os,signal,subprocess,time

EARLY_FINE=('fine_partition',)
PARENT_FINE=('fine_consensus','fine_joint')
LATE_FINE=('fine_assembly','fine_export')
FIXED_FINE=('fine_seeds','fine_match','fine_review','fine_point_grow','fine_point_review','fine_export')
HEAVY={'fine_seeds','fine_match','fine_point_grow','fine_point_review','fine_export','source','normals','superpoints','segmentation','plan','semantic_growth','coarse_review',
       'final_object_refinement','fine_partition','fine_consensus','fine_export'}


def dependencies(names):
    names=list(names)
    fixed=bool(set(names)&(set(FIXED_FINE)-{'fine_export'}))
    fine=set(FIXED_FINE if fixed else EARLY_FINE+PARENT_FINE+LATE_FINE);coarse=[n for n in names if n not in fine and n!='scene_relations']
    deps={};previous=None
    if 'scene_relations' in names:
        if 'fine_export' not in names:raise ValueError('Relations require final fine export')
        deps['scene_relations']={'fine_export'}
    for name in coarse:
        deps[name]={previous} if previous else set();previous=name
    if {'plan','dino_visual','targets','attributes','coarse_review'} <= set(names):
        deps['targets']={'plan'}
        deps['attributes']={'dino_visual','targets'}
    if any(n in names for n in fine):
        if not all(n in names for n in fine) or 'targets' not in names or 'coarse_objects' not in names:
            raise ValueError('Incomplete coarse/fine dependency graph')
        if fixed:
            if any(n in names for n in EARLY_FINE+PARENT_FINE+('fine_assembly',)):raise ValueError('Mixed legacy/fixed identity stages')
            deps.update(fine_seeds={'coarse_objects'},fine_match={'fine_seeds'},fine_review={'fine_match'},
                        fine_point_grow={'fine_review'},fine_point_review={'fine_point_grow'},fine_export={'fine_point_review'})
            return deps
        deps.update(fine_partition={'targets'},fine_consensus={'fine_partition','coarse_objects'},
                    fine_joint={'fine_consensus'},fine_assembly={'fine_joint','coarse_objects'},
                    fine_export={'fine_assembly'})
    return deps


def resources(name):
    result=set()
    if name in HEAVY:result.add('heavy_memory')
    if name in {'joint','fine_joint','fine_seeds','fine_review','fine_point_review','scene_relations'}:result.add('batch_api')
    return result



# Opt-in cross-scan gate for memory/GPU work. API-only stages do not acquire it.
CROSS_SCAN_COMPUTE=HEAVY|{'amg','dino_visual','attributes','consensus','export','coarse_objects','fine_assembly'}

class SharedComputeGate:
    def __init__(self,name,path,cancelled=lambda:False):
        self.name=name;self.path=path;self.cancelled=cancelled;self.stream=None
    def __enter__(self):
        if not self.path or self.name not in CROSS_SCAN_COMPUTE:return self
        import fcntl
        from pathlib import Path
        path=Path(self.path);path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=path.open('a+');announced=False
        try:
            while True:
                if self.cancelled():raise RuntimeError('Cancelled while waiting for shared compute')
                try:fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);return self
                except BlockingIOError:
                    if not announced:
                        import json
                        print(json.dumps({'stage':self.name,'status':'waiting_shared_compute'}),flush=True);announced=True
                    time.sleep(.2)
        except BaseException:
            self.stream.close();self.stream=None;raise
    def __exit__(self,*args):
        if self.stream is not None:self.stream.close();self.stream=None
    def inherited_fds(self):return () if self.stream is None else (self.stream.fileno(),)


def available_memory():
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    except OSError:pass
    return 4*1024**3


class StageProcesses:
    def __init__(self):self.lock=Lock();self.processes=set();self.cancelled=False

    def run(self,command,*,started=None,**kwargs):
        with self.lock:
            if self.cancelled:raise RuntimeError('Pipeline cancelled before worker launch')
            process=subprocess.Popen(command,start_new_session=True,**kwargs);self.processes.add(process)
        try:
            if started is not None:started(process.pid)
            returncode=process.wait()
        finally:
            with self.lock:self.processes.discard(process)
        return subprocess.CompletedProcess(command,returncode)

    def cancel(self):
        with self.lock:self.cancelled=True;processes=list(self.processes)
        for process in processes:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
        deadline=time.monotonic()+5
        for process in processes:
            try:process.wait(timeout=max(.01,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
        for process in processes:
            try:process.wait(timeout=2)
            except subprocess.TimeoutExpired:pass


def schedule(names,run_stage,*,stop_after=None,cancel=lambda:None,memory_available=available_memory):
    names=list(names);deps=dependencies(names)
    wanted=set(names)
    if stop_after:
        if stop_after not in deps:raise ValueError('Unknown stop stage: '+stop_after)
        wanted=set()
        def include(name):
            if name in wanted:return
            wanted.add(name)
            for parent in deps[name]:include(parent)
        include(stop_after)
    done=set();pending=[n for n in names if n in wanted];running={}
    pool=ThreadPoolExecutor(max_workers=2)
    try:
        while pending or running:
            held=set().union(*(resources(n) for n in running.values())) if running else set()
            for name in list(pending):
                if len(running)>=2:break
                if not deps[name]<=done or resources(name)&held:continue
                if running and memory_available()<4*1024**3:continue
                pending.remove(name);running[pool.submit(run_stage,name)]=name;held|=resources(name)
            if not running:raise ValueError('Dependency scheduler has no runnable stage')
            finished,_=wait(running,return_when=FIRST_COMPLETED)
            for future in finished:
                name=running.pop(future);future.result();done.add(name)
    except BaseException:
        cancel()
        for future in running:future.cancel()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    return done
