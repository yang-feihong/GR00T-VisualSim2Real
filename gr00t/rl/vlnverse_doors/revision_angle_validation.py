"""Independent surface witnesses for each serialized scene's first events."""
import math
import numpy as np
from .revision_backend.surface_validation import closest_points


def verify_witnesses(evidence, record, tolerance_m=1e-5):
    hinge=np.asarray(record['hinge_position'])
    checked=0;maximum=0.;maximum_bracket=0.
    with np.load(evidence['geometry_cache']) as geometry:
        moving=geometry['moving']
        for kind,result in evidence['current_geometry'].items():
            fixed=geometry[kind]
            event=result.get('first_event')
            samples=[]
            if result.get('initial'):
                samples.append(result['initial'])
            if event:
                width=event['upper_deg']-event['lower_deg']
                maximum_bracket=max(maximum_bracket,width)
                if not event.get('confirmed') or width>.025001:
                    raise ValueError('Unresolved / coarse contact boundary: '+record['asset_id'])
                samples.append(event['sample'])
            for sample in samples:
                index=sample['fixed_triangle_index']
                if not 0<=index<len(fixed):
                    raise ValueError('Invalid closest-triangle witness: '+record['asset_id'])
                p=np.asarray(sample['fixed_point'])
                on_static=closest_points(fixed[index:index+1],p[None])[0]
                static_error=float(np.linalg.norm(on_static-p))
                angle=math.radians(sample['angle_deg']*record['opening_world_z_sign'])
                c,s=math.cos(angle),math.sin(angle)
                rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
                p=(np.asarray(sample['moving_point'])-hinge)@rotation+hinge
                projected=closest_points(moving,np.broadcast_to(p,(len(moving),3)))
                moving_error=float(np.linalg.norm(projected-p,axis=1).min())
                error=max(static_error,moving_error)
                maximum=max(maximum,error)
                if error>tolerance_m:
                    raise ValueError('Closest-point witness is not on the current surface: '+record['asset_id'])
                if not sample['collision']:
                    gap=float(np.linalg.norm(np.asarray(sample['moving_point'])-sample['fixed_point']))
                    if abs(gap-sample['distance_m'])>1e-8:
                        raise ValueError('Distance / witness disagreement: '+record['asset_id'])
                checked+=1
    return dict(witnesses=checked,maximum_surface_error_m=maximum,
                maximum_contact_bracket_width_deg=maximum_bracket)
