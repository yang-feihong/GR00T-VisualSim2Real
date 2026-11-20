"""Keep the pry witness belonging to the insertion route that actually wins."""
import torch


class PullContinuationWitnesses:
    def __init__(self, count, device, plan):
        self.plan = plan
        self.valid = torch.zeros(count, device=device, dtype=torch.bool)
        self.selected = {}
        self.pending = []

    def begin_batch(self):
        # Alternatives are bounded by the insertion route batch, rather than
        # retaining a trajectory for every endpoint in the entire search grid.
        self.pending.clear()

    def __call__(self, owners, end, orientation, joints):
        result = self.plan(owners, end, orientation, joints)
        self.pending.append((owners.clone(), end.clone(), orientation.clone(), result))
        return result['valid']

    def on_selected(self, owners, end, orientation):
        for candidate_owners, candidate_end, candidate_q, plan in self.pending:
            match = (owners[:, None] == candidate_owners[None])
            match &= (end[:, None] == candidate_end[None]).all(-1)
            match &= (orientation[:, None] == candidate_q[None]).all(-1)
            dest, src = torch.where(match)
            for key, value in plan.items():
                if key == 'valid':
                    continue
                if key not in self.selected:
                    self.selected[key] = value.new_zeros((len(self.valid), *value.shape[1:]))
                self.selected[key][owners[dest]] = value[src]
            self.valid[owners[dest]] = plan['valid'][src]

    def result(self):
        return dict(self.selected, valid=self.valid)
