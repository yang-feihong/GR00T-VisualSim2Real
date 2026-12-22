"""Opt-in, stdlib-only startup tracing. No CUDA fences or simulator dependencies."""
from contextlib import contextmanager
from functools import wraps
import json
import os
import resource
import math
from pathlib import Path
import sys
import threading
import time
import traceback

SWITCH = 'AUTO_OPEN_STARTUP_TIMING'


def enabled():
    return os.environ.get(SWITCH, '0') == '1'


def process_resources():
    """Host-only counters; no GPU synchronization or external subprocess."""
    usage=resource.getrusage(resource.RUSAGE_SELF)
    result=dict(user_cpu_s=usage.ru_utime,system_cpu_s=usage.ru_stime,
                minor_faults=usage.ru_minflt,major_faults=usage.ru_majflt,
                voluntary_switches=usage.ru_nvcsw,involuntary_switches=usage.ru_nivcsw,
                peak_rss_bytes=usage.ru_maxrss*1024)
    try:
        for line in Path('/proc/self/io').read_text().splitlines():
            key,value=line.split(':',1);result[key]=int(value)
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):result['rss_bytes']=int(line.split()[1])*1024
    except (OSError,ValueError):pass
    return result


def summarize(events):
    starts={};completed=[];begins={}
    for event in events:
        if event['event']=='phase_begin':
            starts[event['span_id']]=event;begins[event['span_id']]=event
        elif event['event']=='phase_end':
            completed.append(dict(event));starts.pop(event['span_id'],None)
    grouped={}
    ends={event["span_id"]:event for event in completed}
    children={}
    for begin in begins.values():children.setdefault(begin.get("parent_id"),[]).append(begin)
    for event in completed:
        begin=begins.get(event['span_id'])
        if begin is None:continue
        # Subtract union of direct same-thread child intervals, clipped to parent.
        # Other threads overlap wall time and must not be subtracted or summed.
        lower=begin['elapsed_s'];upper=event['elapsed_s'];intervals=[]
        for child in children.get(event["span_id"],()):
            if child.get('parent_id')==event['span_id'] and child.get('thread_id')==begin.get('thread_id'):
                end=ends.get(child['span_id'],{}).get('elapsed_s',upper)
                left,right=max(lower,child['elapsed_s']),min(upper,end)
                if right>left:intervals.append((left,right))
        covered=0.;cursor=lower
        for left,right in sorted(intervals):
            covered+=max(0.,right-max(cursor,left));cursor=max(cursor,right)
        event['self_wall_s']=max(0.,event['duration_s']-covered)
        event['metadata']={key:value for key,value in begin.items() if key not in event and key!='resources'}
        before=begin.get('resources',{});after=event.get('resources',{})
        event['resource_delta']={key:after[key]-value for key,value in before.items() if key in after}
        key=(event['name'],begin.get('operation'))
        grouped.setdefault(key,[]).append(event)
    aggregates=[]
    for (name,operation),rows in grouped.items():
        durations=sorted(row['duration_s'] for row in rows)
        aggregates.append(dict(name=name,operation=operation,count=len(rows),
            total_inclusive_s=sum(durations),total_self_wall_s=sum(row['self_wall_s'] for row in rows),
            min_s=durations[0],max_s=durations[-1],
            p50_s=durations[math.ceil(len(rows)*.5)-1],p95_s=durations[math.ceil(len(rows)*.95)-1],
            errors=sum(row.get('status')=='error' for row in rows)))
    return dict(schema_version=1,inclusive_durations=True,
                self_wall_definition='inclusive minus union of direct same-thread child intervals; includes uninstrumented work and waits',
                aggregation_note='Totals can overlap across nesting and threads; do not add them as independent startup costs.',
                aggregates=sorted(aggregates,key=lambda row:row['total_self_wall_s'],reverse=True),
                phases=sorted(completed,key=lambda e:e['duration_s'],reverse=True),
                unfinished=list(starts.values()),
                terminal=next((e for e in reversed(events) if e['event']=='startup_end'),None))


class StartupTiming:
    def __init__(self, path=None, interval_s=15.):
        self.active=True;self.path=None;self.events=[];self.counter=0
        self.lock=threading.RLock();self.local=threading.local();self.open={}
        self.stop=threading.Event();self.thread=None;self.interval_s=interval_s
        self.decision_ready=False;self.model_seen=False
        self.started=time.perf_counter();self.main_thread=threading.main_thread().ident
        self.identity=dict(pid=os.getpid(),host=os.uname().nodename,rank=os.environ.get('AUTO_OPEN_RANK'),
                           gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),wave=os.environ.get('AUTO_OPEN_RANK_WAVE'))
        self.entry_ns=os.environ.get('AUTO_OPEN_ENTRY_STARTED_NS')
        if path is not None:self.configure(path)
        stamps={key:os.environ[key] for key in (
            'AUTO_OPEN_ENTRY_STARTED_NS','AUTO_OPEN_FINGERPRINT_STARTED_NS',
            'AUTO_OPEN_FINGERPRINT_FINISHED_NS','AUTO_OPEN_SUPERVISOR_STARTED_NS',
            'AUTO_OPEN_RANK_STARTED_NS') if key in os.environ}
        self.mark('process_start',launcher_timestamps_ns=stamps)

    def configure(self,path):
        if not self.active or self.path is not None:return
        self.path=Path(str(path).replace('{pid}',str(os.getpid())))
        with self.lock:
            pending=self.events[:]
            try:
                self.path.parent.mkdir(parents=True,exist_ok=True)
                with self.path.open('a') as stream:
                    for event in pending:stream.write(json.dumps(event)+'\n')
            except OSError as exc:self._disable(exc);return
        self.thread=threading.Thread(target=self._heartbeat,name='startup-timing',daemon=True)
        self.thread.start()

    def _disable(self,exc):
        self.active=False;self.stop.set()
        print(f'[startup-timing] diagnostic write failed: {exc}',file=sys.stderr,flush=True)

    def mark(self,event,**fields):
        if not self.active:return
        if event in ('phase_begin', 'phase_end'):
            from gr00t.rl.resource_trace import report_boundary
            report_boundary('startup_'+event, startup_span=fields)
        now=time.time()
        record=dict(schema_version=1,event=event,unix_s=now,
                    elapsed_s=time.perf_counter()-self.started,cpu_s=time.process_time(),
                    thread_id=threading.get_ident(),**self.identity,**fields)
        if self.entry_ns:record['launcher_elapsed_s']=now-int(self.entry_ns)/1e9
        rank_start=os.environ.get('AUTO_OPEN_RANK_STARTED_NS')
        if rank_start:record['rank_launch_elapsed_s']=now-int(rank_start)/1e9
        with self.lock:
            if not self.active:return
            self.events.append(record)
            if self.path is not None:
                try:
                    with self.path.open('a') as stream:stream.write(json.dumps(record)+'\n')
                except OSError as exc:self._disable(exc)

    def begin(self,name,**fields):
        if not self.active:return None
        stack=getattr(self.local,'stack',None)
        if stack is None:stack=self.local.stack=[]
        with self.lock:
            if not self.active:return None
            self.counter+=1;token=(self.counter,time.perf_counter(),time.process_time())
            parent=stack[-1][0] if stack else None
            stack.append(token);self.open[token[0]]=dict(name=name,started=token[1],parent_id=parent)
            self.mark('phase_begin',name=name,span_id=token[0],parent_id=parent,resources=process_resources(),**fields)
        return token

    def end(self,token,**fields):
        if token is None or not self.active:return
        with self.lock:
            span=self.open.pop(token[0],None)
            if span is None:return
            stack=getattr(self.local,'stack',[])
            if token in stack:stack.remove(token)
            self.mark('phase_end',name=span['name'],span_id=token[0],
                      parent_id=span['parent_id'],duration_s=time.perf_counter()-token[1],cpu_duration_s=time.process_time()-token[2],resources=process_resources(),**fields)

    @contextmanager
    def phase(self,name,**fields):
        token=self.begin(name,**fields)
        try:yield
        except BaseException as exc:
            self.end(token,status='error',exception_type=type(exc).__name__);raise
        else:self.end(token,status='ok')

    def _heartbeat(self):
        while not self.stop.wait(self.interval_s):
            with self.lock:
                phases=[dict(span_id=key,name=value['name'],duration_s=time.perf_counter()-value['started'])
                        for key,value in self.open.items()]
            frame=sys._current_frames().get(self.main_thread)
            stack=[] if frame is None else [dict(file=s.filename,line=s.lineno,function=s.name)
                                           for s in traceback.extract_stack(frame)[-24:]]
            counters={}
            for name in ('io','status'):
                try:
                    lines=Path('/proc/self/'+name).read_text().splitlines()
                    counters[name]={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in lines
                                    if ':' in line and (name=='io' or line.startswith(('VmRSS:','VmHWM:','Threads:')))}
                except OSError:pass
            threads={thread.ident:thread.name for thread in threading.enumerate()}
            stacks=[dict(thread_id=ident,name=threads.get(ident,'unknown'),frames=[
                dict(file=s.filename,line=s.lineno,function=s.name)
                for s in traceback.extract_stack(frame)[-24:]])
                for ident,frame in sys._current_frames().items() if ident!=threading.get_ident()]
            self.mark('heartbeat',active_phases=phases,main_thread_stack=stack,
                      python_threads=stacks,process=counters,resources=process_resources())

    def finish(self,status='ready',**fields):
        if not self.active:return
        self.stop.set()
        if self.thread is not None and self.thread is not threading.current_thread():self.thread.join(timeout=1.)
        with self.lock:
            self.mark('startup_end',status=status,**fields)
            self.active=False
            events=self.events[:]
        if self.path is not None:
            try:self.path.with_suffix('.summary.json').write_text(json.dumps(summarize(events),indent=2)+'\n')
            except OSError as exc:self._disable(exc)

    def decisions_complete(self,need_model=False):
        self.decision_ready=True
        if not need_model or self.model_seen:self.finish('startup_window_complete')

    def first_model_chunk(self,step):
        if not self.active or self.model_seen:return
        self.model_seen=True;self.mark('first_model_chunk',step=int(step))
        if self.decision_ready:self.finish('startup_window_complete')


class _DisabledTiming:
    active=False
    def configure(self,*args,**kwargs):pass
    def mark(self,*args,**kwargs):pass
    def begin(self,*args,**kwargs):return None
    def end(self,*args,**kwargs):pass
    def finish(self,*args,**kwargs):pass
    def decisions_complete(self,*args,**kwargs):pass
    def first_model_chunk(self,*args,**kwargs):pass
    @contextmanager
    def phase(self,*args,**kwargs):yield


_disabled=_DisabledTiming()
_timing=None


def reset_startup_timing():
    """Start a separate diagnostic window for the next resident-worker job."""
    global _timing
    if _timing is not None:
        _timing.finish('persistent_batch_boundary')
    _timing = None


def get_startup_timing():
    global _timing
    if not enabled():return _disabled
    if _timing is None:
        _timing=StartupTiming(os.environ.get('AUTO_OPEN_STARTUP_TIMING_FILE'))
    return _timing


def startup_phase(name):
    """Disabled at import means the original function, with no per-call wrapper."""
    def decorate(function):
        if not enabled():return function
        @wraps(function)
        def timed(*args,**kwargs):
            timing=get_startup_timing()
            if not timing.active:return function(*args,**kwargs)
            with timing.phase(name):return function(*args,**kwargs)
        return timed
    return decorate


@contextmanager
def startup_methods(specifications):
    """Scope transparent SDK method timers to boot only; restore on every exit.

    Specifications contain (class, method_names, phase_prefix). No profiling
    hooks or GPU fences are installed. Missing methods are explicit evidence of
    SDK-version coverage differences, rather than silently absent timings.
    """
    timing=get_startup_timing()
    if not timing.active:
        yield
        return
    originals=[]
    try:
        for cls,names,prefix in specifications:
            for name in names:
                function=getattr(cls,name,None)
                if not callable(function):
                    timing.mark('sdk_timing_method_missing',class_name=cls.__name__,method=name)
                    continue
                owned=name in vars(cls)
                originals.append((cls,name,owned,vars(cls).get(name)))
                setattr(cls,name,startup_phase(prefix+'.'+name)(function))
        yield
    finally:
        for cls,name,owned,function in reversed(originals):
            if owned:setattr(cls,name,function)
            else:delattr(cls,name)


def timed_call(name,function,*args,**kwargs):
    from gr00t.rl.resource_trace import resource_phase
    with resource_phase(name), get_startup_timing().phase(name):
        return function(*args,**kwargs)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Summarize startup JSONL, including unfinished phases after a crash.')
    parser.add_argument('trace',type=Path)
    args=parser.parse_args()
    events=[]
    for line in args.trace.read_text().splitlines():
        try:events.append(json.loads(line))
        except json.JSONDecodeError:pass  # Preserve usable rows after a partial final write.
    print(json.dumps(summarize(events),indent=2))
