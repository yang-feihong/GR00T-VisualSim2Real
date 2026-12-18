"""Live takeover trigger reusing the formal door contact acceptance rules."""

from dataclasses import asdict, is_dataclass
from types import SimpleNamespace


def unexpected_contacts(contacts, *, before_passage, provenance=None):
    from gr00t.rl.data_collection.door_acceptance import _contact_acceptance_summary
    rows = []
    for contact in contacts:
        row = asdict(contact) if is_dataclass(contact) else dict(contact)
        a, b = row['body_a_path'], row['body_b_path']
        if ('/Robot/' in a) == ('/Robot/' in b):
            continue
        rows.append(dict(row, frame_index=0))
    episode = SimpleNamespace(raw_contacts=rows, raw_audit={}, provenance=provenance or {})
    stage = 'GRASP_HANDLE' if before_passage else 'PASS_THROUGH_DOORWAY'
    result = _contact_acceptance_summary(episode, [stage])
    return tuple(result['abnormal']+result['penetration_violations'])


def unexpected_contact_rows(contacts_by_env,door_open,assets,doorways=None):
    """Turn sparse serialized contact reports into a device control mask.

    Classification reuses formal contact acceptance at the report boundary;
    the control scheduler consumes one tensor rather than checking each env.
    """
    import torch
    opened=door_open.detach().cpu().numpy()
    owners=[]
    for row,contacts in contacts_by_env.items():
        if unexpected_contacts(contacts,before_passage=not bool(opened[row]),
            provenance={'door_asset':assets[row],
                        'vlnverse_doorway':None if doorways is None else doorways[row]}):
            owners.append(row)
    result=torch.zeros_like(door_open,dtype=torch.bool)
    if owners:result[torch.tensor(owners,device=result.device)]=True
    return result


class FingerContactKeys:
    """Encode audited pair identities and independent force peaks at host I/O."""
    def __init__(self):
        self.identities = {}

    def encode(self, contacts_by_env, device):
        import torch
        loads = {}
        for owner, contacts in contacts_by_env.items():
            for contact in contacts:
                row = asdict(contact) if is_dataclass(contact) else contact
                a, b = row['body_a_path'], row['body_b_path']
                if ('/Robot/' in a) == ('/Robot/' in b):
                    continue
                robot, other = (a, b) if '/Robot/' in a else (b, a)
                name = robot.rsplit('/', 1)[-1]
                if name not in ('link06', 'gripperMover'):
                    continue
                # Do not merge two separate objects, or the two fingers.
                identity = (robot, other)
                pair = self.identities.setdefault(identity, len(self.identities))
                if pair >= 2**31:
                    raise ValueError('Contact-pair identity exceeds packed key range')
                key = (int(owner) << 32) | (pair << 1) | int(name == 'gripperMover')
                force = float(row.get('max_contact_force', float('nan')))
                previous = loads.get(key, 0.)
                loads[key] = max(previous, force) if force == force and previous == previous else float('nan')
        keys = sorted(loads)
        return (torch.tensor(keys, device=device, dtype=torch.long),
                torch.tensor([loads[key] for key in keys], device=device, dtype=torch.float32))
