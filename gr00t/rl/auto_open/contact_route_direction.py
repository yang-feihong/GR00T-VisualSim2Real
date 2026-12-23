"""Time direction adapters for the same contact/departure planning problem."""
import torch


def reverse_active(value,length):
    """Reverse each valid command sequence; keep terminal padding stationary.

    No retiming, normalization or interpolation takes place. All endpoint
    representations and all intermediate published command values survive.
    """
    tick=torch.arange(value.shape[1],device=value.device)[None]
    source=(length[:,None]-1-tick).clamp(0,value.shape[1]-1)
    index=source.reshape(*source.shape,*([1]*(value.ndim-2))).expand_as(value)
    return value.gather(1,index)


class ArrivalGuide:
    """Present a departure certificate/witness in actual grasp command order.

    The optimizer works from the contact endpoint to the free endpoint. This
    adapter only reverses its saved commands for the caller; it is never an
    execution-layer operation and cannot change any admitted command value.
    """
    def __init__(self,departure,length):
        self.departure=departure
        self.length=length

    def __getattr__(self,key):
        return getattr(self.departure,key)

    @property
    def inverse_witness(self):
        value=self.departure.inverse_witness
        return None if value is None else reverse_active(value,self.length)

    @property
    def capture_phase_samples(self):
        return self.length-1-self.departure.release_phase_samples

    @torch.no_grad()
    def certify(self,p,q,a,length,*,owners=None):
        from .release_constraints import release_departure_sample
        rp,rq,ra=(reverse_active(value,length)for value in (p,q,a))
        ix=torch.arange(len(self.departure.rows),device=p.device)if owners is None else owners
        self.departure.release_phase_samples[ix]=release_departure_sample(rp,rq,length)
        return self.departure.certify(rp,rq,ra,length,owners=owners)
