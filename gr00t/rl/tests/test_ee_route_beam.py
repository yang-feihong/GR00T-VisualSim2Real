"""Independent oracle for diverse GPU frontier pruning and exact ties."""
import torch
from gr00t.rl.auto_open.ee_route_beam import frontier

def test_frontier_matches_independent_state_and_tie_oracle():
    torch.manual_seed(811)
    n,nz,na,candidates,width=7,3,4,110,16
    states=2*nz*na
    for trial in range(30):
     state=torch.randint(0,states,(n,candidates))
     state[:,:states]=torch.arange(states)
     cost=torch.randint(0,6,(n,candidates)).double()
     seconds=torch.randint(1,4,(n,candidates)).double()
     if trial%2:
      cost[:,states:]=cost[:,states:].masked_fill(torch.rand(n,candidates-states)<.3,torch.inf)
     actual=frontier(cost,seconds,state,nz=nz,na=na,width=width)
     for row in range(n):
      best={}
      for slot in range(candidates):
       key=int(state[row,slot]);value=(float(cost[row,slot]),float(seconds[row,slot]),slot)
       if key not in best or value<best[key]:best[key]=value
      diverse=[]
      for phase in range(2):
       for aperture in range(na):
        choices=[phase*nz*na+z*na+aperture for z in range(nz)]
        winner=min(choices,key=lambda key:(*best[key][:2],key))
        diverse.append(winner)
      global_order=sorted(best,key=lambda key:(*best[key][:2],key))
      seen=set();expected=[]
      for key in diverse+global_order:
       if key not in seen and best[key][0]!=float('inf'):
        seen.add(key);expected.append(best[key][2])
       if len(expected)==width:break
      assert actual[row].tolist()==expected,(trial,row,actual[row].tolist(),expected)
