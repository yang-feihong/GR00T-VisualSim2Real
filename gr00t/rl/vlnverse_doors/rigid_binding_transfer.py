"""Transfer a source body binding only across verified identical rigid CAD copies."""
import numpy as np


def rigid_match(source,target,tolerance_m=1e-5):
    """Return an evidence-bearing rigid match; mismatch does not reject an asset."""
    source=np.asarray(source,dtype=float);target=np.asarray(target,dtype=float)
    if source.shape!=target.shape or source.ndim!=2 or source.shape[1]!=3 or len(source)<4:
        return dict(status='not_a_verified_rigid_copy',reason='point_correspondence_shape_differs')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Source correspondence contains nonfinite points')
    center=source.mean(0);destination=target.mean(0)
    u,values,vt=np.linalg.svd((source-center).T@(target-destination))
    rotation=vt.T@u.T
    if np.linalg.det(rotation)<0:
        vt[-1]*=-1;rotation=vt.T@u.T
    translation=destination-center@rotation.T
    error=np.linalg.norm(source@rotation.T+translation-target,axis=-1)
    maximum=float(error.max())
    if maximum>tolerance_m:
        return dict(status='not_a_verified_rigid_copy',reason='all_vertex_rigid_residual_exceeds_tolerance',max_vertex_error_m=maximum)
    if not np.allclose(rotation[:,2],[0,0,1],atol=1e-6):
        return dict(status='not_a_verified_rigid_copy',reason='copy_requires_non_yaw_rotation',max_vertex_error_m=maximum)
    return dict(status='verified_rigid_copy',rotation=rotation.tolist(),translation_m=translation.tolist(),
        max_vertex_error_m=maximum,vertex_count=len(source),tolerance_m=tolerance_m,
        reflection_or_scale_applied=False)
