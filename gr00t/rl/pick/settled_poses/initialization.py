"""GPU validation against the offline-reviewed major posture group."""
import math
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class SelectedSettledClasses:
    def __init__(self, episodes, device):
        from gr00t.rl.pick.settled_poses.catalog import reviewed_entry
        from gr00t.rl.pick.settled_poses.sampling import sampling_for_asset

        rotations, scales, normals, enabled, limits = [], [], [], [], []
        class_rows, member_rows, grouped = [], [], []
        for episode in episodes:
            asset = episode['asset']
            params = asset.get('randomization', {})
            selected = params.get('settled_pose')
            enabled.append(selected is not None)
            rotations.append(params.get('canonical_rotation', [[1,0,0],[0,1,0],[0,0,1]]))
            scales.append(params.get('scale_xyz', [1,1,1]))
            normals.append(selected['up_native'] if selected else [0,0,1])
            limits.append(math.cos(math.radians(selected['angle_tolerance_deg'])) if selected else -1.)
            has_group = selected is not None and 'group_id' in selected
            grouped.append(has_group)
            if has_group:
                source = asset.get('_variant_source', asset)
                name = source.get('source_instance_id', source.get('instance_id', source.get('name')))
                entry = reviewed_entry(name)
                review = sampling_for_asset(source, entry)
                if selected['catalog_id'] != entry['catalog_id'] or selected['sampling_id'] != review['sampling_id']:
                    raise ValueError(f'{name}: recorded posture group review is stale')
                group = next(g for g in review['groups'] if g['group_id'] == selected['group_id'])
                class_rows.append([c['up_native'] for c in entry['classes']])
                member_rows.append([c['class_id'] in group['class_ids'] for c in entry['classes']])
            else:
                # Legacy descriptors without a group retain their recorded check.
                class_rows.append([normals[-1]])
                member_rows.append([True])
        self.rotation = torch.tensor(rotations, device=device, dtype=torch.float32)
        self.scale = torch.tensor(scales, device=device, dtype=torch.float32)
        self.normal = torch.tensor(normals, device=device, dtype=torch.float32)
        self.enabled = torch.tensor(enabled, device=device, dtype=torch.bool)
        self.limit = torch.tensor(limits, device=device, dtype=torch.float32)
        self.grouped = torch.tensor(grouped, device=device, dtype=torch.bool)
        width = max(map(len, class_rows))
        self.classes = torch.zeros(len(episodes), width, 3, device=device)
        self.valid = torch.zeros(len(episodes), width, device=device, dtype=torch.bool)
        self.members = torch.zeros_like(self.valid)
        for row, (classes, members) in enumerate(zip(class_rows, member_rows)):
            size = len(classes)
            self.classes[row, :size] = torch.tensor(classes, device=device)
            self.valid[row, :size] = True
            self.members[row, :size] = torch.tensor(members, device=device)
        self.classes = torch.nn.functional.normalize(self.classes, dim=-1)

    def checks(self, object_state):
        q = object_state[:,3:7].clone(); q[:,1:] *= -1
        up = torch.zeros_like(object_state[:,:3]); up[:,2] = 1
        local = _quat_rotate(q, up)
        native = torch.bmm(local[:,None], self.rotation).squeeze(1) * self.scale
        native = torch.nn.functional.normalize(native, dim=-1)
        cosine = (native * self.normal).sum(-1).clamp(-1,1)
        scores = (native[:,None] * self.classes).sum(-1).clamp(-1,1)
        nearest = scores.masked_fill(~self.valid, -torch.inf).argmax(-1)
        same_group = self.members.gather(1, nearest[:,None]).squeeze(1)
        group_cosine = scores.masked_fill(~self.members, -torch.inf).amax(-1)
        accepted = torch.where(self.grouped, same_group, cosine >= self.limit)
        error = torch.where(self.grouped, group_cosine, cosine)
        return (~self.enabled) | accepted, torch.acos(error.clamp(-1,1)).rad2deg()
