"""Transient resource admission; no on-disk queue state or model-policy changes."""
import json
import os
from pathlib import Path
from .execution_tuning import hardware, GIB
import socket
import threading
import time
import subprocess
import math
import signal


def _process_tree(root):
    """Return a process and its descendants for cooperative stage freezing."""
    parents={}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            text=(entry/'stat').read_text()
            parts=text[text.rfind(')')+2:].split()
            parents[int(entry.name)]=int(parts[1])
        except (OSError,ValueError,IndexError):
            continue
    chosen={int(root)};changed=True
    while changed:
        extra={pid for pid,parent in parents.items() if parent in chosen}-chosen
        chosen|=extra;changed=bool(extra)
    return chosen


def _signal_process_tree(root, sig):
    """Freeze or resume a pipeline worker and its active stage child."""
    pids=_process_tree(root)
    ordered=sorted(pids,reverse=(sig==signal.SIGSTOP))
    for pid in ordered:
        try:os.kill(pid,sig)
        except ProcessLookupError:pass
        except PermissionError:continue

# Initial estimates, GiB. These are scheduling estimates, not hard memory limits.
# Exact raw-pixel support is materialized across all frames by plan and coarse
# finalizers. They are memory-heavy even when no GPU/model/API work is active.
# 574/648-frame overlap exhausted 16 GiB RAM + 4 GiB swap (2026-11-30);
# budget these phases like segmentation, not like an API-only planner.
# Fine export retains its parent arrays while a nested DINO worker runs;
# reserve the combined tree, including its GPU, rather than a PLY writer alone.
BASE = {'source':(5,2),'normals':(2,0),'superpoints':(4,0),
        'amg':(6,5),'segmentation':(13,4),'plan':(10,0),'dino_visual':(5,3),
        'targets':(2,0),'attributes':(10,2),'consensus':(10,2),
        'coarse_review':(10,2),'semantic_growth':(10,2),'final_object_refinement':(10,2),
        'fine_seeds':(6,0),'fine_match':(9,6),'fine_review':(9,6),
        'fine_point_grow':(2,0),'fine_point_review':(2,0),
        'fine_partition':(6,1),'fine_consensus':(5,1),'fine_joint':(3,0),
        'fine_assembly':(5,1),'fine_export':(12,3),'scene_relations':(4,0),'product':(4,0)}


# Only targets is a verified API/image-transport worker. Mixed local/model
# phases (including semantic_growth, consensus and fine assembly) stay heavy.
API_STAGES = frozenset({'targets'})
HEAVY_STAGES = frozenset({
    'segmentation','plan','dino_visual','attributes','consensus',
    'coarse_review','semantic_growth','final_object_refinement',
    'fine_match','fine_review','fine_partition','fine_consensus',
    'fine_assembly','fine_export'})
# fine_seeds is a handoff point. Once the elder scene reaches it, a younger
# scene may start its next stage while the elder waits for the seed response.
YIELD_STAGES = API_STAGES | frozenset({'fine_seeds'})

def estimate(stage, frames=300):
    ram,gpu=BASE.get(stage,(3,1))
    scale=max(.5,min(4.,float(frames)/400))
    return ram*scale,gpu


def snapshot():
    ram=hardware()['available_bytes']/GIB
    if not ram:raise RuntimeError('No available RAM in current process limits')
    gpu=None
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                         capture_output=True,text=True,check=True,timeout=3)
        values=[float(x)/1024 for x in r.stdout.splitlines() if x.strip()]
        if values:gpu=min(values)
    except (OSError,ValueError,subprocess.SubprocessError):pass
    return ram,gpu


def memory_pressure():
    try:
        values = {}
        for line in Path('/proc/pressure/memory').read_text().splitlines():
            name, rest = line.split(None, 1)
            values[name] = float(next(x.split('=')[1] for x in rest.split()
                                      if x.startswith('avg10=')))
        return values.get('some', 0.0), values.get('full', 0.0)
    except (OSError, StopIteration, ValueError):
        return 0.0, 0.0


def total_capacity():
    """Physical ceilings distinguish an impossible request from a busy device."""
    ram = hardware()['ram_bytes']/GIB
    gpu = None
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=memory.total',
            '--format=csv,noheader,nounits'], capture_output=True, text=True,
            check=True, timeout=3)
        values = [float(x) / 1024 for x in result.stdout.splitlines() if x.strip()]
        if values:
            gpu = min(values)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return ram, gpu


def process_ram(pid):
    parents={};rss={}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            text=(p/'stat').read_text();parts=text[text.rfind(')')+2:].split()
            parents[int(p.name)]=int(parts[1]);rss[int(p.name)]=int(parts[21])*os.sysconf('SC_PAGE_SIZE')/1024**3
        except (OSError,ValueError,IndexError):pass
    chosen={pid};changed=True
    while changed:
        extra={p for p,parent in parents.items() if parent in chosen}-chosen
        chosen|=extra;changed=bool(extra)
    return sum(rss.get(p,0) for p in chosen)


def global_realsg_rss():
    """RSS of all active RealSG worker trees visible to this user.

    Stage leases can disappear when a worker is interrupted between its
    checkpoint and broker disconnect. Counting the process trees independently
    prevents a new heavy stage from being admitted on top of such an orphan.
    """
    roots = []
    for path in Path('/proc').glob('[0-9]*'):
        try:
            args = (path / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        except OSError:
            continue
        if any(('run_scene.py' in arg or arg.endswith('/stages/pipeline.py')) for arg in args):
            try:
                roots.append(int(path.name))
            except ValueError:
                pass
    if not roots:
        return 0.0
    # Reuse one process table so overlapping roots are not double-counted.
    parents = {}; rss = {}
    for path in Path('/proc').glob('[0-9]*'):
        try:
            parts = (path / 'stat').read_text()
            parts = parts[parts.rfind(')') + 2:].split()
            parents[int(path.name)] = int(parts[1])
            rss[int(path.name)] = int(parts[21]) * os.sysconf('SC_PAGE_SIZE') / GIB
        except (OSError, ValueError, IndexError):
            continue
    chosen = set(roots)
    changed = True
    while changed:
        extra = {pid for pid, parent in parents.items() if parent in chosen} - chosen
        chosen |= extra
        changed = bool(extra)
    return sum(rss.get(pid, 0.0) for pid in chosen)


def gpu_by_tree(roots):
    try:
        r=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
            '--format=csv,noheader,nounits'],text=True,capture_output=True,check=True,timeout=3)
        usage={int(a.strip()):float(b.strip())/1024 for a,b in
               (line.split(',') for line in r.stdout.splitlines() if line.strip())}
    except (OSError,ValueError,subprocess.SubprocessError):return {}
    result={pid:usage.get(pid,0) for pid in roots}
    for pid,gib in usage.items():
        ancestor=pid;seen=set()
        while ancestor>1 and ancestor not in seen:
            seen.add(ancestor)
            if ancestor in result:
                if ancestor!=pid:result[ancestor]+=gib
                break
            try:
                stat=Path('/proc',str(ancestor),'stat').read_text()
                ancestor=int(stat[stat.rfind(')')+2:].split()[1])
            except (OSError,ValueError,IndexError):break
    return result


class Budget:
    def __init__(self, reserve_ram=2.,reserve_gpu=1.):
        self.reserve_ram=reserve_ram;self.reserve_gpu=reserve_gpu
        self.leases={};self.peaks={};self.capacity_ram=None
    def set_capacity(self, capacity):
        self.capacity_ram = capacity[0] if capacity and math.isfinite(capacity[0]) else None
    def request(self,stage,frames):
        scale=max(.5,min(4.,frames/400))
        ram,gpu=estimate(stage,frames)
        learned=self.peaks.get(stage,(0,0))
        return max(ram,learned[0]*scale),max(gpu,learned[1])
    def decision(self,stage,frames,free,observed=None,gpus=None,pressure=None):
        observed=observed or {};ram,gpu=self.request(stage,frames)
        pressure = pressure or (0.0, 0.0)
        active_rss = observed.get('__global__', sum(observed.values()))
        if stage in HEAVY_STAGES and (pressure[0] >= 2.0 or pressure[1] >= 0.2):
            return {'reason':'memory_pressure','required_ram_gb':ram,'required_gpu_gb':gpu,
                'available_ram_gb':free[0] if free else None,
                'available_gpu_gb':free[1] if free else None,
                'reserved_ram_gb':active_rss,'reserved_gpu_gb':0.0,
                'active_rss_gb':active_rss,'keep_free_ram_gb':self.reserve_ram,
                'keep_free_gpu_gb':self.reserve_gpu,'active_leases':len(self.leases),
                'pressure_some_avg10':pressure[0],'pressure_full_avg10':pressure[1]}
        if self.capacity_ram is not None and stage in HEAVY_STAGES and +                active_rss + ram + max(4.0, self.reserve_ram) > self.capacity_ram:
            return {'reason':'rss_capacity','required_ram_gb':ram,'required_gpu_gb':gpu,
                'available_ram_gb':free[0] if free else None,
                'available_gpu_gb':free[1] if free else None,
                'reserved_ram_gb':active_rss,'reserved_gpu_gb':0.0,
                'active_rss_gb':active_rss,'keep_free_ram_gb':self.reserve_ram,
                'keep_free_gpu_gb':self.reserve_gpu,'active_leases':len(self.leases),
                'capacity_ram_gb':self.capacity_ram}
        owners={};gpu_owners={}
        active_leases=[lease for lease in self.leases.values() if not lease.get('preempted')]
        for lease in active_leases:
            owners[lease['pid']]=owners.get(lease['pid'],0)+lease['ram']
            gpu_owners[lease['pid']]=gpu_owners.get(lease['pid'],0)+lease['gpu']
        pending_ram=sum(max(0,v-observed.get(p,0)) for p,v in owners.items())
        pending_gpu=sum(max(0,v-(gpus or {}).get(p,0)) for p,v in gpu_owners.items())
        reason=None
        if any(lease.get('exclusive') for lease in active_leases):reason='exclusive_worker_running'
        elif free is None or not math.isfinite(free[0]):reason='memory_telemetry_unavailable'
        elif free[0]-pending_ram-ram<self.reserve_ram:reason='insufficient_ram'
        elif gpu and (free[1] is None or not math.isfinite(free[1])):reason='gpu_telemetry_unavailable'
        elif gpu and free[1]-pending_gpu-gpu<self.reserve_gpu:reason='insufficient_vram'
        return {'reason':reason,'required_ram_gb':ram,'required_gpu_gb':gpu,
            'available_ram_gb':free[0] if free is not None else None,
            'available_gpu_gb':free[1] if free is not None else None,
            'reserved_ram_gb':pending_ram,'reserved_gpu_gb':pending_gpu,
            'keep_free_ram_gb':self.reserve_ram,'keep_free_gpu_gb':self.reserve_gpu,
            'active_leases':len(self.leases)}

    def solo_decision(self,stage,frames,free,observed=None,gpus=None,pressure=None):
        # Estimates gate heavy-worker overlap. Already admitted API workers keep
        # their unconsumed reservation but do not make the compute slot busy.
        # Runtime allocation remains authoritative for the first heavy worker.
        decision=self.decision(stage,frames,free,observed,gpus,pressure)
        active_leases=[lease for lease in self.leases.values() if not lease.get('preempted')]
        heavy_active=any(x['stage'] not in API_STAGES for x in active_leases)
        solo_over_capacity=(decision['reason']=='rss_capacity' and not active_leases
                            and stage in HEAVY_STAGES)
        if (heavy_active or (stage in API_STAGES and self.leases)
                or (decision['reason'] not in {'insufficient_ram','insufficient_vram'}
                    and not solo_over_capacity)):
            return decision
        if free is None or not math.isfinite(free[0]) or free[0]<=0:
            return {**decision,'reason':'memory_telemetry_unavailable'}
        # Existing API tasks must retain room to finish; their observed memory
        # is already excluded from MemAvailable, so reserve only the remainder.
        if active_leases and free[0]<=decision['reserved_ram_gb']+self.reserve_ram:
            return decision
        gpu=decision['required_gpu_gb']
        if gpu and (free[1] is None or not math.isfinite(free[1])):
            return {**decision,'reason':'gpu_telemetry_unavailable'}
        if gpu and free[1]<=0:
            return {**decision,'reason':'insufficient_vram'}
        return {**decision,'reason':None,'keep_free_ram_gb':0.0,
                'keep_free_gpu_gb':0.0,'exclusive':True,
                'admission_basis':'api_overlap_first_compute' if self.leases else 'idle_queue_first_worker',
                'estimate_exceeds_available':(
                    decision['required_ram_gb']>free[0] or
                    bool(gpu and gpu>free[1]))}

    def admit(self,key,stage,frames,pid,free,observed=None,gpus=None,exclusive=False,pressure=None):
        decision=(self.solo_decision if exclusive else self.decision)(stage,frames,free,observed,gpus,pressure)
        if decision['reason'] is not None:return False
        if exclusive and not decision.get('exclusive'):return False
        ram,gpu=decision['required_ram_gb'],decision['required_gpu_gb']
        self.leases[key]={'stage':stage,'frames':frames,'pid':pid,'ram':ram,'gpu':gpu,'peak_ram':0.,'peak_gpu':0.,'exclusive':exclusive}
        return True
    def observe(self,observed,gpus=None):
        # Multiple concurrent stages of one scan cannot be attributed separately;
        # only a sole stage yields an attributable, conservative process-tree peak.
        for key,lease in self.leases.items():
            if lease.get('preempted'):
                continue
            if sum(x['pid']==lease['pid'] for x in self.leases.values())==1:
                lease['peak_ram']=max(lease['peak_ram'],observed.get(lease['pid'],0))
                lease['peak_gpu']=max(lease['peak_gpu'],(gpus or {}).get(lease['pid'],0))
    def release(self,key):
        lease=self.leases.pop(key,None)
        if lease and (lease['peak_ram'] or lease['peak_gpu']):
            scale=max(.5,min(4.,lease['frames']/400))
            old=self.peaks.get(lease['stage'],(0,0))
            self.peaks[lease['stage']]=(max(old[0],lease['peak_ram']*1.3/scale),max(old[1],lease['peak_gpu']*1.3))


class ResourceBroker:
    def __init__(self,reserve_ram=2.,reserve_gpu=1.,sampler=snapshot,capacity_sampler=total_capacity,
                 idle_timeout_s=120.,heartbeat_s=1.,allow_heavy_overlap=False):
        self.budget=Budget(reserve_ram,reserve_gpu);self.sampler=sampler
        self.address='\0realsg-resources-'+str(os.getpid())+'-'+str(time.monotonic_ns())
        self.server=socket.socket(socket.AF_UNIX);self.server.bind(self.address);self.server.listen()
        self.server.settimeout(.2);self.clients={};self.pending=[];self.stop=threading.Event()
        self.capacity=None;self.capacity_sampler=capacity_sampler;self.idle_timeout_s=idle_timeout_s
        self.heartbeat_s=heartbeat_s;self.last_messages={};self.idle_since={};self.error=None
        self.active_scenes=set()
        self.started_stage_history={};self.completed_stage_history={};self.handoff_consumed=set()
        self.preempted_scene_orders=set()
        self.allow_heavy_overlap=bool(allow_heavy_overlap)
        self.parallel_seeds = os.environ.get('REALSG_SEED_WORKERS') in ('2', '3')
        self.registered_scenes=set();self.lock=threading.Lock();self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    @property
    def env_address(self):return '@'+self.address[1:]
    def run(self):
        try:
            self._run()
        except Exception as error:
            self.error=repr(error)
        finally:
            # A dead broker must wake waiting clients instead of leaving a live
            # socket owned by a thread which can no longer make decisions.
            for conn in list(self.clients):
                self._drop(conn)
            self.server.close()

    def check_health(self):
        if not self.thread.is_alive() and not self.stop.is_set():
            raise RuntimeError('Resource coordinator failed: '+str(self.error))

    def register_scene(self,index):
        with self.lock:
            self.active_scenes.add(index)
            self.started_stage_history.setdefault(index,set())
            self.completed_stage_history.setdefault(index,set())

    def finish_scene(self,index):
        with self.lock:
            self._resume_preempted()
            self.active_scenes.discard(index)
            self.started_stage_history.pop(index,None)
            self.completed_stage_history.pop(index,None)
            self.handoff_consumed.discard(index)

    def mark_stage_complete(self,index,stage):
        if stage not in {'targets','fine_seeds'}:
            return
        with self.lock:
            self.completed_stage_history.setdefault(index,set()).add(stage)

    def _younger_compute_leases(self,order):
        return [(conn,lease) for conn,lease in self.budget.leases.items()
                if self.clients.get(conn,{}).get('scene_order',0)>order
                and lease['stage'] not in API_STAGES]

    def _preempt_younger(self,order):
        changed=False
        for conn,lease in self._younger_compute_leases(order):
            if lease.get('preempted'):
                continue
            scene_order=self.clients.get(conn,{}).get('scene_order',0)
            # SIGSTOP leaves a CUDA context and its VRAM allocated. Terminate
            # the current stage instead. The queue relaunches this scene from
            # its durable stage/frame checkpoint after the elder is admitted.
            _signal_process_tree(lease['pid'],signal.SIGTERM)
            lease['preempted']=True
            lease['preempt_requested']=True
            self.preempted_scene_orders.add(scene_order)
            changed=True
        return changed

    def was_preempted(self,index):
        with self.lock:
            return index in self.preempted_scene_orders

    def clear_preempted(self,index):
        with self.lock:
            self.preempted_scene_orders.discard(index)

    def _resume_preempted(self):
        # The queue thread may finish a scene while the broker thread drops a
        # disconnected lease. Iterate over a snapshot so that a concurrent
        # release cannot invalidate the live dict iterator and kill the whole
        # coordinator during shutdown/recovery.
        for lease in list(self.budget.leases.values()):
            if lease.get('preempted'):
                _signal_process_tree(lease['pid'],signal.SIGCONT)
                lease['preempted']=False

    def can_overlap(self,index):
        """Report successor eligibility without consuming the handoff."""
        with self.lock:
            if self.allow_heavy_overlap:
                # Throughput mode overlaps only while an existing scene is in
                # AMG. Source, segmentation and fine stages keep one heavy
                # scene because blind duplication mainly adds contention.
                stages = [lease['stage'] for lease in self.budget.leases.values()]
                return (self.active_scenes == {index} and bool(stages) and
                        all(stage == 'amg' for stage in stages))
            handoff={'targets','fine_seeds'}
            started=self.started_stage_history.get(index,set())
            completed=self.completed_stage_history.get(index,set())
            return (self.active_scenes=={index}
                    and not any(lease['stage'] in HEAVY_STAGES
                                for lease in self.budget.leases.values()
                                if not lease.get('preempted'))
                    and bool(handoff & (started | completed))
                    and index not in self.handoff_consumed)

    def consume_overlap(self,index):
        """Claim a ready handoff only after resource admission succeeds."""
        with self.lock:
            if self.allow_heavy_overlap:
                stages=[lease['stage'] for lease in self.budget.leases.values()]
                return (self.active_scenes=={index} and bool(stages)
                        and all(stage=='amg' for stage in stages))
            handoff={'targets','fine_seeds'}
            ready=(self.active_scenes=={index}
                   and not any(lease['stage'] in HEAVY_STAGES
                               for lease in self.budget.leases.values()
                               if not lease.get('preempted'))
                   and bool(handoff & (self.started_stage_history.get(index,set())
                                       | self.completed_stage_history.get(index,set())))
                   and index not in self.handoff_consumed)
            if ready:self.handoff_consumed.add(index)
            return ready

    def _priority_wait(self,req,decision=None):
        if self.allow_heavy_overlap:
            return None
        # Keep the oldest scene's place even between leases (validation,
        # checkpoint commits, packaging). A running younger stage can finish.
        order=req.get('scene_order',0)
        with self.lock:
            oldest=min(self.active_scenes,default=order)
        if order>oldest:
            # Only the oldest scan can own multiple in-flight seed requests.
            # A younger compute lease may be terminated during handoff.
            if req['stage']=='fine_seeds' and getattr(self, 'parallel_seeds', False):
                return 'earlier_scene_priority'
            older_leases=[lease for conn,lease in self.budget.leases.items()
                          if self.clients.get(conn,{}).get('scene_order',0)==oldest
                          and not lease.get('preempted')]
            if not older_leases or all(lease['stage'] in YIELD_STAGES for lease in older_leases):
                self._resume_preempted()
                return None
            return 'earlier_scene_priority'
        if order==oldest and req.get('stage') in API_STAGES:
            # The elder scene has released its heavy priority. Resume any
            # younger stage that was frozen during the handoff.
            self._resume_preempted()
            return None
        if order==oldest:
            younger_heavy=any(self.clients[c].get('scene_order',0)>order and
                lease['stage'] not in API_STAGES and not lease.get('preempted')
                for c,lease in self.budget.leases.items())
            if younger_heavy:
                # An elder stage may share resources when its live estimate
                # fits. If it does not fit, freeze the younger heavy stage
                # immediately so the elder scene is never delayed by overlap.
                if decision is not None and decision.get('reason') is None:
                    return None
                if decision is None or decision.get('reason') in {
                        'insufficient_ram','insufficient_vram','exclusive_worker_running'}:
                    self._preempt_younger(order)
                    return None
                return decision.get('reason','earlier_scene_priority')
        return None

    def _drop(self,conn):
        self.budget.release(conn);self.clients.pop(conn,None)
        if conn in self.pending:self.pending.remove(conn)
        self.last_messages.pop(conn,None);self.idle_since.pop(conn,None)
        conn.close()

    def _run(self):
        import select
        free=None;observed={};gpus={};pressure=(0.0,0.0);next_sample=0
        while not self.stop.is_set():
            conn=None
            try:
                conn,_=self.server.accept();conn.settimeout(.5)
                data=b''
                while not data.endswith(b'\n') and len(data)<4096:
                    part=conn.recv(4096)
                    if not part:break
                    data+=part
                req=json.loads(data)
                if not isinstance(req,dict) or not isinstance(req.get('stage'),str) or not isinstance(req.get('frames'),int) or req['frames']<1 or not isinstance(req.get('pid'),int) or not isinstance(req.get('scene_order',0),int) or req.get('scene_order',0)<0:
                    raise ValueError('Malformed resource request')
                self.clients[conn]=req;self.pending.append(conn)
                self.registered_scenes.add(req.get('scene_order',0))
            except socket.timeout:
                if conn is not None:conn.close()
            except (OSError,ValueError):
                if self.stop.is_set():break
                if conn is not None:conn.close()
            for conn in list(self.clients):
                try:
                    if select.select([conn],[],[],0)[0]:
                        conn.recv(64)
                        self._drop(conn)
                except OSError:
                    self._drop(conn)
            if self.clients and time.monotonic()>=next_sample:
                if self.capacity is None:
                    self.capacity=self.capacity_sampler()
                    self.budget.set_capacity(self.capacity)
                try:
                    free=self.sampler();pressure=memory_pressure()
                except (OSError,RuntimeError):free=None
                observed={pid:process_ram(pid) for pid in {r['pid'] for r in self.clients.values()}}
                observed['__global__'] = global_realsg_rss()
                gpus=gpu_by_tree(observed);self.budget.observe(observed,gpus);next_sample=time.monotonic()+1
            self.grant_pending(free,observed,gpus,pressure)

    def _waiting(self,conn,decision,now):
        req=self.clients[conn]
        decision=dict(decision)
        # A scheduling estimate above physical capacity is not proof that
        # the worker cannot run. Let the first worker attempt it exclusively.
        fatal=False
        if hasattr(self,'idle_since'):
            if self.budget.leases or decision['reason']=='earlier_scene_priority':self.idle_since.pop(conn,None)
            else:
                since=self.idle_since.setdefault(conn,now)
                decision['idle_wait_s']=round(now-since,1)
                if now-since>=self.idle_timeout_s:
                    decision['blocked_reason']=decision['reason']
                    decision['reason']='no_active_worker_can_release_resources';fatal=True
        payload={'status':'resource_error' if fatal else 'waiting_resources',
                 'stage':req['stage'],**decision}
        if not hasattr(self,'last_messages'):return fatal
        last=self.last_messages.get(conn)
        if fatal or last is None or now-last>=self.heartbeat_s:
            try:
                conn.sendall((json.dumps(payload)+'\n').encode())
                self.last_messages[conn]=now
            except OSError:self._drop(conn)
        if fatal and conn in self.clients:self._drop(conn)
        return fatal

    def grant_pending(self,free,observed=None,gpus=None,pressure=None):
        # Earlier scenes retain priority; blocked younger requests still receive
        # diagnostic heartbeats so silence is never mistaken for useful work.
        ordered=sorted(self.pending,key=lambda conn:self.clients[conn].get('scene_order',0))
        blocker=None;now=time.monotonic()
        for conn in ordered:
            if conn not in self.clients:continue
            req=self.clients[conn]
            decision=self.budget.decision(req['stage'],req['frames'],free,observed,gpus,pressure)
            priority=self._priority_wait(req,decision)
            if priority:
                self._waiting(conn,{**decision,'reason':priority},now)
                continue
            # Priority handling may have frozen a younger heavy worker. Re-read
            # the admission budget after that handoff before granting the elder.
            decision=self.budget.decision(req['stage'],req['frames'],free,observed,gpus,pressure)
            if blocker is not None:
                decision['blocked_reason']=decision['reason']
                decision['reason']='earlier_scene_priority'
                decision['blocking_stage']=blocker['stage']
                decision['blocking_scene_order']=blocker.get('scene_order',0)
            with self.lock:
                oldest=min(self.active_scenes,default=req.get('scene_order',0))
            elder_request=req.get('scene_order',0)==oldest
            if (blocker is None and not self.allow_heavy_overlap
                    and req['stage'] in HEAVY_STAGES):
                decision=self.budget.solo_decision(req['stage'],req['frames'],free,observed,gpus,pressure)
            if decision['reason'] is not None:
                self._waiting(conn,decision,now)
                blocker=blocker or req
                continue
            if self.budget.admit(conn,req['stage'],req['frames'],req['pid'],free,observed,gpus,exclusive=decision.get('exclusive',False),pressure=pressure):
                try:
                    if decision.get('exclusive'):
                        conn.sendall((json.dumps({'status':'resource_admitted','stage':req['stage'],
                            'mode':'exclusive',**decision})+chr(10)).encode())
                    conn.sendall(b'go'+bytes([10]))
                    # A stage is considered started when the broker has
                    # admitted it and released the worker. This lets the
                    # queue open the next scene as soon as targets or
                    # fine_seeds begins, without waiting for its completion
                    # event to travel back through stdout.
                    if req['stage'] in {'targets','fine_seeds'}:
                        with self.lock:
                            self.started_stage_history.setdefault(
                                req.get('scene_order',0), set()).add(req['stage'])
                    self.pending.remove(conn)
                    if hasattr(self,'idle_since'):self.idle_since.pop(conn,None)
                except OSError:
                    if hasattr(self,'last_messages'):self._drop(conn)
                    else:
                        self.budget.release(conn);self.clients.pop(conn,None)
                        self.pending.remove(conn);conn.close()

    def has_registered_scene(self,index):
        return index in self.registered_scenes

    def has_waiting(self):
        return bool(self.pending)

    def close(self):
        self.stop.set();self.thread.join(timeout=8)
        for conn in list(self.clients):self._drop(conn)
        self.server.close()


class ResourceLease:
    def __init__(self,stage,address,frames=300,cancelled=lambda:False,scene_order=None,
                 heartbeat_timeout_s=15.):
        self.stage=stage;self.address=address;self.frames=frames;self.cancelled=cancelled;self.conn=None
        self.heartbeat_timeout_s=heartbeat_timeout_s
        self.scene_order=int(os.environ.get('REALSG_SCENE_ORDER','0')) if scene_order is None else scene_order
    def __enter__(self):
        self.conn=socket.socket(socket.AF_UNIX);self.conn.settimeout(.5)
        try:
            self.conn.connect('\0'+self.address[1:])
            self.conn.sendall((json.dumps({'stage':self.stage,'frames':self.frames,'pid':os.getpid(),'scene_order':self.scene_order})+'\n').encode())
            last_message=time.monotonic();buffer=b'';last_display=None
            while True:
                if self.cancelled():raise RuntimeError('Cancelled while waiting for resource budget')
                try:
                    data=self.conn.recv(16384)
                    if not data:raise RuntimeError('Resource coordinator disconnected')
                    last_message=time.monotonic();buffer+=data
                    while b'\n' in buffer:
                        line,buffer=buffer.split(b'\n',1)
                        if line==b'go':return self
                        payload=json.loads(line)
                        if payload.get('status')=='resource_admitted':
                            print(json.dumps(payload),flush=True)
                            continue
                        if payload.get('status')=='resource_error':
                            raise RuntimeError('Resource admission failed: '+json.dumps(payload,ensure_ascii=False))
                        if payload.get('status')!='waiting_resources':
                            raise RuntimeError('Invalid resource coordinator response')
                        display_key=(payload.get('reason'),payload.get('blocking_stage'))
                        if display_key!=last_display:
                            print(json.dumps(payload),flush=True);last_display=display_key
                except socket.timeout:
                    if time.monotonic()-last_message>self.heartbeat_timeout_s:
                        raise RuntimeError('Resource coordinator heartbeat timed out; no worker was started')
        except BaseException:self.conn.close();self.conn=None;raise
    def __exit__(self,*args):
        if self.conn:
            self.conn.close();self.conn=None
