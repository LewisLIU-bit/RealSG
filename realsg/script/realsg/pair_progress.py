"""Display all queued scenes and concurrent stages using durable progress."""
import json,re,threading,datetime,shutil,time
from pathlib import Path
from .terminal_progress import TerminalProgress
from .progress import bar

WAITING = {'waiting_shared_compute', 'waiting_memory', 'waiting_resources'}
FINISHED = {'complete', 'failed', 'interrupted', 'packaged_verified'}


def display_status(row):
    """Keep intentional checkpoint handoffs distinct from real failures."""
    status = row.get('status')
    if status == 'failed' and row.get('exit_code') in {-15, 143}:
        return 'checkpoint_handoff'
    if status == 'interrupted':
        return 'paused_for_checkpoint'
    return status


class QueueTerminalProgress(TerminalProgress):
    """Persistent scene rows with every concurrent stage visible underneath."""
    def __init__(self, stream=None, scans=()):
        super().__init__(stream)
        self.scans = list(scans)
        self.scene_rows = {scan: {'status': 'queued'} for scan in scans}
        self.dashboard_lines = 0
        self.last_lines = None

    def set_scene(self, scan, row):
        with self.lock:
            self.scene_rows[scan] = dict(row)
            if scan not in self.scans:
                self.scans.append(scan)
            self._draw()

    def render_lines(self, width=None):
        import textwrap
        width = max(20, width or shutil.get_terminal_size((120, 20)).columns - 1)
        lines = []
        for scan in self.scans:
            # Some stage progress events intentionally omit a scene-level
            # status. Keep the dashboard renderable while active stages are
            # tracked separately below.
            status = display_status(self.scene_rows[scan]) or 'queued'
            entries = [(name[len(scan)+1:], row) for name, row in self.active.items()
                       if name.startswith(scan + '/')]
            # The total number of scenes and all active stages stay visible,
            # including when a scene has two independently running branches.
            lines.extend(textwrap.wrap(scan + '  ' + ('running' if entries else status), width) or [''])
            for stage, row in entries:
                phase = row.get('phase')
                state = row.get('queue_status') or display_status(row) or 'running'
                text = stage + (' / ' + str(phase) if phase and not stage.endswith('/' + str(phase)) else '') + '  ' + state
                if row.get('mode') == 'exclusive':
                    text += ' [exclusive]'
                if row.get('reason'):
                    text += ' (' + str(row['reason']) + ')'
                    for kind in ('ram', 'gpu'):
                        need,free=row.get('required_'+kind+'_gb'),row.get('available_'+kind+'_gb')
                        if need is not None:
                            text += f' {kind}: need={need:.2f}GiB free=' + (f'{free:.2f}GiB' if free is not None else 'unknown')
                if isinstance(row.get('percent'), (int, float)):
                    text += f"  Substep {bar(row['percent'], 10)} {row['percent']:.1f}%"
                    if 'completed' in row and 'total' in row:
                        text += f" {row['completed']}/{row['total']}"
                    if row['percent'] >= 100:
                        text += ' (substep complete; stage still running)'
                elif state not in WAITING:
                    text += '  progress pending'
                lines.extend(textwrap.wrap(text, width, initial_indent='  ', subsequent_indent='    ') or [''])
        return lines

    def _clear(self):
        if not self.dashboard_lines:
            return
        stream = self._stream()
        stream.write('\r')
        if self.dashboard_lines > 1:
            stream.write(f'\x1b[{self.dashboard_lines - 1}A')
        # Clear only the dashboard below the cursor, leaving earlier events.
        stream.write('\x1b[J')
        self.dashboard_lines = 0
        self.visible = False
        self.last_lines = None

    def _draw(self):
        if not self._tty():
            return
        lines = self.render_lines()
        if lines == self.last_lines:
            return
        self._clear()
        self._stream().write('\r\n'.join(lines))
        self._stream().flush()
        self.dashboard_lines = len(lines)
        self.last_lines = lines
        self.visible = bool(lines)

    def event(self, row):
        with self.lock:
            self._clear()
            self._stream().write(json.dumps(row, ensure_ascii=False) + '\n')
            self._stream().flush()
            self._draw()

    def update(self, name, value):
        with self.lock:
            self.active[name] = dict(value)
            self._draw()

    def close(self):
        with self.lock:
            if self.dashboard_lines:
                self._stream().write('\n')
            self._stream().flush()
            self.dashboard_lines = 0
            self.last_lines = None
            self.visible = False


class PairProgress:
    def __init__(self,root,scans,stream=None,outputs=None):
        self.root=Path(root);self.scans=scans;self.display=QueueTerminalProgress(stream,scans)
        self.outputs={key:Path(value) for key,value in (outputs or {}).items()}
        self.started={};self.stage_states={};self.waiting_since={}
        self.lock=threading.RLock();self.active=set();self.offsets={};self.console_offsets={};self.buffers={};self.stderr_marks={};self.channel_cache={};self.labels={}

    def consume(self, scan, line):
        with self.lock:
            try: row = json.loads(line)
            except ValueError:
                self.display.event({'scan': scan, 'message': line.rstrip()})
                return
            if not isinstance(row, dict):
                self.display.event({'scan': scan, 'message': line.rstrip()})
                return
            stage, status = row.get('stage'), row.get('status')
            if stage:
                key = (scan, stage)
                self.stage_states[key] = status
                label = scan + '/' + stage
                old_label = self.labels.pop(key, None)
                with self.display.lock:
                    previous = dict(self.display.active.pop(old_label or label, {}))
                    self.display.active.pop(label, None)
                if status == 'running':
                    self.active.add(key)
                    self.waiting_since.pop(key, None)
                    self.stderr_marks.pop(key, None)
                    if row.get('utc'):
                        try: self.started[key] = int(datetime.datetime.fromisoformat(row['utc']).timestamp()*1e9)
                        except (ValueError, TypeError): pass
                    # A new stage/attempt must not inherit the previous phase's percent.
                    self.display.update(label, {**row, 'queue_status': 'running'})
                elif status == 'resource_admitted':
                    self.active.add(key)
                    self.waiting_since.pop(key, None)
                    self.display.update(label, {**row, 'queue_status': 'running'})
                elif status in WAITING:
                    self.active.add(key)
                    self.waiting_since[key] = time.time_ns()
                    self.display.update(label, {**previous, **row, 'queue_status': status})
                elif status is None and isinstance(row.get('percent'), (float, int)):
                    self.active.add(key)
                    self.display.update(label, {**previous, **row, 'queue_status': 'running'})
                else:
                    self.active.discard(key)
                stage_finished = status in {'complete', 'reused_verified', 'imported_verified'}
                self.display.set_scene(scan, {'status': 'running' if stage_finished or any(k[0] == scan for k in self.active) else status})
                row = {**row, 'stage': label}
            else:
                if status in FINISHED:
                    for key in list(self.active):
                        if key[0] == scan:
                            self.active.discard(key)
                            self.labels.pop(key, None)
                    with self.display.lock:
                        for label in list(self.display.active):
                            if label.startswith(scan + '/'):
                                self.display.active.pop(label)
                if status:
                    self.display.set_scene(scan, row)
                row = {'scan': scan, **row}
            self.display.event(row)

    def poll_console(self):
        for scan in self.scans:
            path=self.root/(scan+'.console.log');offset=self.console_offsets.get(scan,0)
            try:
                with path.open() as f:
                    if path.stat().st_size<offset:offset=0
                    f.seek(offset);text=f.read();self.console_offsets[scan]=f.tell()
            except FileNotFoundError:continue
            pending=self.buffers.get(('console',scan),'')+text;lines=pending.split('\n');self.buffers[('console',scan)]=lines.pop()
            for line in lines:self.consume(scan,line)
    def _read_channel(self,path,kind):
        try:stat=path.stat()
        except FileNotFoundError:return None
        mark=(stat.st_size,stat.st_mtime_ns)
        cached=self.channel_cache.get(path)
        if cached is not None and cached[0]==mark:return cached[1]
        with path.open('rb') as f:
            f.seek(max(0,stat.st_size-32768));tail=f.read().decode('utf-8',errors='replace')
        row=self.parse_channel(tail,kind)
        result=(stat.st_mtime_ns,row) if row is not None else None
        self.channel_cache[path]=(mark,result)
        return result

    @staticmethod
    def parse_channel(tail,kind):
        row=None
        if kind=='stderr':
            matches=list(re.finditer(r'([^\r\n]*?):\s*\d+(?:\.\d+)?%\|[^\r\n]*?\|\s*(\d+)\s*/\s*(\d+)\s*\[',tail))
            if matches:
                match=matches[-1];done,total=int(match[2]),int(match[3])
                if total>0 and 0<=done<=total:
                    row={'completed':done,'total':total,'percent':round(100*done/total,1),'phase':match[1].strip()}
        else:
            for line in reversed(tail.splitlines()):
                try:value=json.loads(line)
                except ValueError:continue
                if not isinstance(value,dict):continue
                if kind=='stdout':
                    if not value.get('mv3dis_step'):continue
                    done,total=value.get('frames_done'),value.get('frames')
                    if not isinstance(done,int) or not isinstance(total,int) or total<=0 or not 0<=done<=total:continue
                    row={'completed':done,'total':total,'percent':round(100*done/total,1),'phase':value['mv3dis_step']}
                elif isinstance(value.get('percent'),(float,int)) or value.get('phase'):row=value
                if row is not None:break
        return row

    def poll_progress(self):
        with self.lock:
            for scan,stage in sorted(self.active):
                key=(scan,stage)
                root=self.outputs.get(scan,self.root/scan)/'construction/build/execution'
                candidates=[]
                for suffix,kind in [('.stderr.log','stderr'),('.stdout.log','stdout'),('.stdout.progress.jsonl','progress')]:
                    value=self._read_channel(root/(stage+suffix),kind)
                    if value is not None and value[0]>=max(self.started.get(key,0),self.waiting_since.get(key,0)):candidates.append(value)
                if not candidates:continue
                stamp,latest=max(candidates,key=lambda item:item[0])
                if self.stderr_marks.get(key)==(stamp,latest):continue
                self.stderr_marks[key]=(stamp,latest)
                phase=latest.get('phase');label=scan+'/'+stage+('/'+phase if phase else '')
                old=self.labels.get(key)
                if old is not None and old!=label:
                    with self.display.lock:self.display.active.pop(old,None)
                with self.display.lock:self.display.active.pop(scan+'/'+stage,None)
                self.labels[key]=label
                self.display.update(label,latest)
                self.stage_states[key] = 'running'
                self.waiting_since.pop(key, None)
    def close(self):self.display.close()
