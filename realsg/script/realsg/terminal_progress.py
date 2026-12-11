"""One transient terminal line shared by parallel stages; durable lifecycle records."""
import json,shutil,sys,threading
from .progress import bar


class TerminalProgress:
    def __init__(self,stream=None):
        self.stream=stream;self.lock=threading.Lock();self.active={};self.visible=False

    def _stream(self):return self.stream if self.stream is not None else sys.stdout
    def _tty(self):return bool(getattr(self._stream(),'isatty',lambda:False)())
    def _clear(self):
        if self.visible:self._stream().write('\r\x1b[2K');self.visible=False
    def _draw(self):
        if not self._tty() or not self.active:return
        width=max(20,shutil.get_terminal_size((120,20)).columns-1)
        pieces=[]
        for name,row in self.active.items():
            percent=row.get('percent',0)
            counts=(' '+str(row['completed'])+'/'+str(row['total'])) if 'completed' in row else ''
            pieces.append(f"{name} {bar(percent,12)} {percent:.1f}%{counts}")
        text=' | '.join(pieces)
        if len(text)>width:text=text[:width-3]+'...'
        self._stream().write('\r\x1b[2K'+text);self._stream().flush();self.visible=True

    def update(self,name,value):
        with self.lock:
            self.active[name]=dict(value)
            self._draw()

    def event(self,row):
        with self.lock:
            self._clear()
            name=row.get('stage');status=row.get('status')
            if name:
                if status=='running':self.active[name]={'percent':0}
                else:self.active.pop(name,None)
            self._stream().write(json.dumps(row,ensure_ascii=False)+'\n');self._stream().flush()
            self._draw()

    def close(self):
        with self.lock:self._clear();self._stream().flush()


TERMINAL=TerminalProgress()
