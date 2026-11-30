from types import SimpleNamespace as NS
import torch

def test_stage_reports_count_exhaustion_separately_from_geometric_failure(monkeypatch):
    from gr00t.rl.tests.test_pregrasp_reachability import _gpu_pregrasp_case
    from gr00t.rl.auto_open import joint_grasp_precheck as precheck
    coordinator,fsm,state,_,failures=_gpu_pregrasp_case(fail_all=True,monkeypatch=monkeypatch)
    qualification=precheck.qualify_grasp
    def limited(*args):
        result=qualification(*args)
        result['diagnostics']['search_count_exhausted']=torch.tensor([True,False])
        return result
    monkeypatch.setattr(precheck,'qualify_grasp',limited)
    coordinator.plan_grasp(fsm,state,torch.tensor([0,1]))
    assert sorted(failures)==[(0,62),(1,47)]
    assert fsm.grasp_path.length.sum()==0
