"""Read both physical finger reactions without cancelling opposed contacts."""

import torch


class VWBGripperContactForces:
    def __init__(self):
        self._body_names = None
        self._body_ids = None

    def __call__(self, env, state, rows, dtype):
        # The robot boundary already resolves fixed jaw=link06 and moving
        # jaw=gripperMover. Use that canonical pair rather than reinterpret an
        # EE-frame name (gripper_link) as the fixed jaw's physical rigid body.
        fingers = state.get('finger_contact_forces_w')
        if fingers is not None:
            if fingers.ndim != 3 or fingers.shape[1:] != (2, 3):
                raise ValueError('Expected fixed and moving finger forces with shape (N, 2, 3)')
            return fingers[rows].to(dtype=dtype)
        contacts = state.get('contact_forces_w')
        if contacts is None:
            raise ValueError('Gripper feedback requires measured finger contact forces')
        names = tuple(state.get('contact_body_names') or getattr(env, 'body_names', [])
                      or getattr(getattr(env, 'contact_sensor', None), 'body_names', []))
        if len(names) != contacts.shape[1]:
            raise ValueError('Measured contact body mapping mismatch')
        if names != self._body_names or self._body_ids.device != rows.device:
            index = {str(name).rsplit('/', 1)[-1].lower(): i for i, name in enumerate(names)}
            # The native USD welds the fixed pad into link06. An unmerged
            # gripper_link is a fallback for adapters retaining a separate body.
            fixed = index.get('link06', index.get('gripper_link'))
            moving = index.get('grippermover')
            if fixed is None or moving is None:
                raise ValueError('Both fixed and moving gripper bodies are required')
            self._body_ids = torch.tensor([fixed, moving], device=rows.device, dtype=torch.long)
            self._body_names = names
        return contacts[rows[:, None], self._body_ids[None]].to(dtype=dtype)
