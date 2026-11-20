"""Durable work stealing, fenced leases, tail splitting and population bounds."""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager


class Queue:
    def __init__(self,path,config):
        self.db=sqlite3.connect(path,timeout=30,isolation_level=None,check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS config(value TEXT);
        CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY,side INTEGER,ref INTEGER,
          begin INTEGER,count INTEGER,state TEXT,owner TEXT,token TEXT,deadline REAL,
          started REAL,attempts INTEGER DEFAULT 0,result TEXT);
        CREATE TABLE IF NOT EXISTS observations(side INTEGER,ref INTEGER,point INTEGER,bits INTEGER,
          PRIMARY KEY(side,ref,point));
        ''')
        value=json.dumps(config,sort_keys=True)
        old=self.db.execute('SELECT value FROM config').fetchone()
        if old and old[0]!=value:raise ValueError('Queue configuration/source mismatch')
        self.config=config
        if not old:
            with self.transaction():
                self.db.execute('INSERT INTO config VALUES(?)',(value,))
                # Interleave sides and references per spatial block. Cheap
                # rejection evidence suppresses later references of that block.
                for begin in range(0,config['points'],config['chunk']):
                    for ref in range(config['references']):
                        for side in range(2):
                            self.add(side,ref,begin,min(config['chunk'],config['points']-begin))

    @contextmanager
    def transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.db.execute('COMMIT')
        except BaseException:
            self.db.execute('ROLLBACK');raise

    def add(self,side,ref,begin,count):
        self.db.execute("INSERT INTO tasks(side,ref,begin,count,state)VALUES(?,?,?,?,'pending')",(side,ref,begin,count))

    def decided(self):
        c=self.config; n=c['points']; starts=c['starts']; refs=c['references']; required=c['required']
        seen=[[[0]*n for _ in range(starts)]for _ in range(2)]
        good=[[[0]*n for _ in range(starts)]for _ in range(2)]
        size=self.db.execute('SELECT COUNT(*)FROM observations').fetchone()[0]
        cached=getattr(self,'_population_cache',None)
        if cached is not None and cached[0]==size:return cached[1],cached[2]
        sums=','.join(f'SUM((bits >> {s}) & 1)'for s in range(starts))
        for side,point,count,*passes in self.db.execute(
                f'SELECT side,point,COUNT(*),{sums} FROM observations GROUP BY side,point'):
            for s in range(starts):
                seen[side][s][point]=count;good[side][s][point]=passes[s]
        result=[];qualified=[]
        for point in range(n):
            known=[];accept=[]
            for s in range(starts):
                yes=all(good[side][s][point]>=required for side in range(2))
                no=any(good[side][s][point]+refs-seen[side][s][point]<required for side in range(2))
                known.append(yes or no);accept.append(yes)
            result.append(all(known));qualified.append(accept)
        self._population_cache=(size,result,qualified)
        return result,qualified

    def _split(self,row,size=None):
        task,side,ref,begin,count=row
        self.db.execute("UPDATE tasks SET state='split',token=NULL WHERE id=?",(task,))
        size=self.config['tail_chunk'] if size is None else size
        for offset in range(begin,begin+count,size):self.add(side,ref,offset,min(size,begin+count-offset))

    def claim(self,owner,fingerprint,now=None):
        if fingerprint in self.config.get('compatible_result_fingerprints', []):
            # Rolling backend upgrade: finish the in-flight result, then retire
            # this revision rather than claiming another slow block.
            return dict(state='complete')
        if fingerprint!=self.config['fingerprint']:raise ValueError('Worker source mismatch')
        now=time.time() if now is None else now
        with self.transaction():
            self.db.execute("UPDATE tasks SET state=CASE WHEN attempts>=? THEN 'failed' ELSE 'pending' END,token=NULL WHERE state='running' AND deadline<=?",(self.config.get('max_attempts',3),now))
            done,_=self.decided()
            pending=self.db.execute("SELECT id,side,ref,begin,count FROM tasks WHERE state='pending' ORDER BY begin,ref,side,id").fetchall()
            remaining=[]
            for row in pending:
                if all(done[row[3]:row[3]+row[4]]):self._skip(row[0])
                else:remaining.append(row)
            pending=remaining
            # Small tail units; only one split per parent, all children retain
            # disjoint intervals. Running parents are fenced before replacement.
            if len(pending)<=2*self.config['workers']:
                for row in pending:
                    if row[4]>self.config['tail_chunk']:self._split(row)
                pending=self.db.execute("SELECT id,side,ref,begin,count FROM tasks WHERE state='pending' ORDER BY begin,ref,side,id").fetchall()
            if not pending:
                slow=self.db.execute("SELECT id,side,ref,begin,count FROM tasks WHERE state='running' AND count>? AND started<? ORDER BY started LIMIT 1",(1,now-self.config.get('tail_after_s',30))).fetchone()
                if slow:self._split(slow,size=1);pending=self.db.execute("SELECT id,side,ref,begin,count FROM tasks WHERE state='pending' ORDER BY id").fetchall()
            if not pending:
                failed=self.db.execute("SELECT count(*) FROM tasks WHERE state='failed'").fetchone()[0]
                running=self.db.execute("SELECT count(*) FROM tasks WHERE state='running'").fetchone()[0]
                return dict(state='failed' if failed else ('wait' if running else 'complete'))
            task,side,ref,begin,count=pending[0];token=uuid.uuid4().hex
            self.db.execute("UPDATE tasks SET state='running',owner=?,token=?,deadline=?,started=?,attempts=attempts+1 WHERE id=?",(owner,token,now+self.config['lease_s'],now,task))
            return dict(state='task',id=task,side=side,reference=ref,begin=begin,count=count,
                        token=token,evaluate=[not x for x in done[begin:begin+count]])

    def _skip(self,task):
        self.db.execute("UPDATE tasks SET state='skipped' WHERE id=?",(task,));return True

    def heartbeat(self,task,token,now=None):
        now=time.time() if now is None else now
        with self.transaction():
            return bool(self.db.execute("UPDATE tasks SET deadline=? WHERE id=? AND state='running' AND token=? AND deadline>?",(now+self.config['lease_s'],task,token,now)).rowcount)

    def complete(self,task,token,valid,evaluated,result,now=None):
        now=time.time() if now is None else now
        with self.transaction():
            row=self.db.execute("SELECT side,ref,begin,count FROM tasks WHERE id=? AND state='running' AND token=? AND deadline>?",(task,token,now)).fetchone()
            if not row:return False
            side,ref,begin,count=row
            if len(valid)!=count or len(evaluated)!=count or any(len(v)!=self.config['starts']for v in valid):raise ValueError('Wrong observation shape')
            decided,_=self.decided()
            for i,(v,known) in enumerate(zip(valid,evaluated)):
                if not known and not decided[begin+i]:raise ValueError('Cannot skip an unresolved point')
                if known:
                    bits=sum(int(bool(x))<<s for s,x in enumerate(v))
                    self.db.execute('INSERT INTO observations VALUES(?,?,?,?)',(side,ref,begin+i,bits))
            self.db.execute("UPDATE tasks SET state='done',result=? WHERE id=?",(result,task))
            return True

    def status(self):
        done,qualified=self.decided()
        return dict(tasks=dict(self.db.execute('SELECT state,count(*) FROM tasks GROUP BY state')),
                    points_decided=sum(done),points=self.config['points'],
                    qualified=[sum(v[s]for v in qualified)for s in range(self.config['starts'])])
