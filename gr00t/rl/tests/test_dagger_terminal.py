"""Earlier episodes keep their own terminal geometry as the batch continues."""
from types import SimpleNamespace

import torch

from gr00t.rl.auto_open.dagger_terminal import DaggerTerminalSnapshot


def geometry(n):
    return SimpleNamespace(num_envs=n, device='cpu',
        _tail_clearance=lambda state, rows:state['clearance'][rows],
        _doorway_open=lambda state, rows:state['opened'][rows])


def test_fifty_different_end_times_ignore_later_inactive_robot_and_door_drift():
    n=50;fsm=geometry(n)
    state=dict(clearance=torch.full((n,),-1.),opened=torch.zeros(n,dtype=torch.bool))
    terminal=DaggerTerminalSnapshot(fsm,state)
    for frame in range(1,n+1):
        active=torch.arange(n)>=frame-1
        state['clearance'].fill_(-99.)
        state['clearance'][active]=frame*.01
        state['opened'][:]=active
        terminal.observe(fsm,state,active,frame)
    torch.testing.assert_close(terminal.clearance,torch.arange(1,n+1)*.01)
    assert terminal.opened.all()
    assert terminal.state_frame.tolist()==list(range(1,n+1))
    assert (state['clearance'][:-1]<0).all()


def test_zero_action_rows_keep_the_initial_observation():
    fsm=geometry(2)
    state=dict(clearance=torch.tensor([.2,-1.]),opened=torch.tensor([True,False]))
    terminal=DaggerTerminalSnapshot(fsm,state)
    state['clearance'][:]=torch.tensor([-5.,.1]);state['opened'][:]=False
    terminal.observe(fsm,state,torch.tensor([False,True]),8)
    torch.testing.assert_close(terminal.clearance,torch.tensor([.2,.1]))
    assert terminal.opened.tolist()==[True,False]
    assert terminal.state_frame.tolist()==[0,8]
