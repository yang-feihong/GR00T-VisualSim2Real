"""The planner's fixed Adam update without training-framework lazy startup.

Only two dense parameters, fixed rates and the existing default Adam constants
are supported. Numerical equivalence is tested against torch.optim.Adam.
"""
import math
import torch


class JointAdam:
    def __init__(self, parameters, rates):
        self.groups=[(p,rate,torch.zeros_like(p),torch.zeros_like(p))
                     for p,rate in zip(parameters,rates)]
        self.iteration=0

    def zero_grad(self, *, set_to_none=True):
        if not set_to_none:
            raise ValueError('The joint planner uses set_to_none=True')
        for parameter,_,_,_ in self.groups:
            parameter.grad=None

    @torch.no_grad()
    def step(self):
        self.iteration+=1
        beta1,beta2=.9,.999
        bias1=1-beta1**self.iteration
        bias2_sqrt=math.sqrt(1-beta2**self.iteration)
        for parameter,rate,first,second in self.groups:
            gradient=parameter.grad
            first.lerp_(gradient,1-beta1)
            second.mul_(beta2).addcmul_(gradient,gradient,value=1-beta2)
            denominator=(second.sqrt()/bias2_sqrt).add_(1e-8)
            parameter.addcdiv_(first,denominator,value=-rate/bias1)
