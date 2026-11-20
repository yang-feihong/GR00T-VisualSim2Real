from gr00t.rl.auto_open.gap_recompute.queue import Queue
import pytest


def config(**kw):
    c=dict(fingerprint='locked',points=8,references=3,required=2,starts=2,
           chunk=4,tail_chunk=1,workers=1,lease_s=20,tail_after_s=5,max_attempts=3)
    c.update(kw);return c


def finish(q,t,valid=None,now=1):
    valid=valid or [[False,False]]*t['count']
    return q.complete(t['id'],t['token'],valid,t['evaluate'],'result',now=now)


def test_version_and_restart_preserve_accepted_observations(tmp_path):
    p=tmp_path/'q.sqlite';c=config();q=Queue(p,c)
    with pytest.raises(ValueError):q.claim('bad','other',now=0)
    t=q.claim('w','locked',now=0);assert finish(q,t)
    q=Queue(p,c);assert q.status()['tasks']['done']==1
    with pytest.raises(ValueError):Queue(p,config(fingerprint='other'))


def test_dead_worker_reclaimed_and_old_token_fenced(tmp_path):
    q=Queue(tmp_path/'q',config())
    t=q.claim('lost','locked',now=0)
    new=q.claim('replacement','locked',now=21)
    assert new['id']==t['id'] and new['token']!=t['token']
    assert not finish(q,t,now=22)
    assert finish(q,new,now=22)


def test_tail_running_task_is_split_and_old_parent_cannot_publish(tmp_path):
    q=Queue(tmp_path/'q',config(points=4,references=1,required=1,workers=1))
    # Seed a running coarse task directly to model one left at the tail.
    with q.transaction():
        q.db.execute("DELETE FROM tasks")
        q.add(0,0,0,4)
        q.db.execute("UPDATE tasks SET state='running',owner='slow',token='old',started=0,deadline=100")
    child=q.claim('idle','locked',now=6)
    assert child['count']==1 and child['begin']==0
    assert not q.heartbeat(1,'old',now=6)
    assert not q.complete(1,'old',[[True,True]]*4,[True]*4,'stale',now=6)
    rows=q.db.execute("SELECT begin,count FROM tasks WHERE state IN ('pending','running')").fetchall()
    assert sorted(rows)==[(i,1)for i in range(4)]


def test_population_bounds_skip_only_decided_points_and_not_unknowns(tmp_path):
    q=Queue(tmp_path/'q',config(points=2,chunk=1,tail_chunk=1,references=3,required=2))
    tasks=[]
    while True:
        t=q.claim('worker','locked',now=0)
        if t['state']=='complete':break
        assert t['state']=='task'
        # Point0 left fails two references -> rejected for both starts.
        # Point1 both sides pass two refs -> accepted; third refs unnecessary.
        valid=[[t['begin']==1,t['begin']==1]]
        assert finish(q,t,valid=valid)
        tasks.append(t)
    done,qualified=q.decided()
    assert done==[True,True] and qualified==[[False,False],[True,True]]
    assert q.status()['tasks']['skipped']>0
    assert len(tasks)<2*3*2


def test_cannot_publish_an_unexamined_unresolved_point(tmp_path):
    q=Queue(tmp_path/'q',config())
    t=q.claim('w','locked',now=0)
    with pytest.raises(ValueError,match='unresolved'):
        q.complete(t['id'],t['token'],[[False,False]]*t['count'],[False]*t['count'],'bad',now=1)
    assert q.db.execute('SELECT COUNT(*)FROM observations').fetchone()[0]==0


def test_retry_limit_produces_failed_state_not_silent_success(tmp_path):
    q=Queue(tmp_path/'q',config(points=1,chunk=1,tail_chunk=1,references=1,required=1,max_attempts=2))
    a=q.claim('w','locked',now=0);b=q.claim('w2','locked',now=21)
    assert a['id']==b['id']
    q.claim('w3','locked',now=42)
    assert q.status()['tasks']['failed']==1


def test_straggler_smaller_than_normal_tail_chunk_can_still_be_split(tmp_path):
    q=Queue(tmp_path/'q',config(points=8,chunk=8,tail_chunk=8,references=1,required=1))
    with q.transaction():
        q.db.execute("DELETE FROM tasks")
        q.add(0,0,0,8)
        q.db.execute("UPDATE tasks SET state='running',owner='slow',token='old',started=0,deadline=100")
    child=q.claim('idle','locked',now=6)
    assert child['count']==1
    assert q.db.execute("SELECT COUNT(*)FROM tasks WHERE state IN ('pending','running')").fetchone()[0]==8


def test_audited_backend_upgrade_retires_only_approved_old_workers(tmp_path):
    q=Queue(tmp_path/'upgrade.sqlite',config(fingerprint='new',compatible_result_fingerprints=['old']))
    assert q.claim('old-worker','old',now=0)==dict(state='complete')
    with pytest.raises(ValueError):q.claim('unknown-worker','unapproved',now=0)
    task=q.claim('new-worker','new',now=0)
    assert task['state']=='task'
