"""Offline geometric explanations for unresolved native hardware; no policy rules.

A silhouette classification is evidence about source meshes, not authored joint
membership or proof that a door cannot be adapted. Never infer handle absence
from failure of the opposed-shaft recognizer.
"""
import numpy as np

EXPLANATIONS = {
    'paired_handles_share_one_mesh': '门两面的把手区域合在同一个独立网格内，不能按两个独立轴杆配对；仍需解析其中的转轴及底座归属。',
    'lever_and_backplate_share_mesh': '独立于门板的同一网格同时包含横向把手和竖向底座轮廓；当前要求把手能独立运动、底座随门板运动，不能将该网格整体绑定为把手，须先分离活动把手与底座。',
    'separate_lever_mesh_axis_not_resolved': '已有独立横向把手网格，门板与把手能够区分；当前轴杆／端盖配对没有确定可用转轴及下压方向，属于解析未完成。',
    'vertical_hardware_no_horizontal_press_lever': '自由边有独立竖向拉手形几何，没有横向下压杆；原文件没有把手关节，不能直接套用横杆下压机构，也不等于没有把手。',
    'compact_multiple_hardware_features': '紧凑独立五金网格包含横向伸出部分和不同高度的圆形安装区域，尚未拆出活动把手与固定安装件。',
    'hardware_long_axis_not_in_leaf_tangent': '独立五金的最长水平尺寸沿当前测量的门法向，而非门板切向；需核验五金轴线与门板测量坐标，不能把当前配对失败解释为无把手。',
    'hardware_shape_requires_further_review': '自由边存在独立五金几何，但现有形状证据不足以区分活动把手和固定附件；具体原网格、尺寸与边界已列出，未确认缺少把手。',
}


def describe_unresolved_hardware(clouds, source_paths, normal_xy, hinge_world):
    normal = np.r_[np.asarray(normal_xy, dtype=float), 0.]
    normal /= np.linalg.norm(normal)
    tangent = np.cross([0., 0., 1.], normal)
    basis = np.array([normal, tangent, [0., 0., 1.]])
    projected = [np.asarray(p) @ basis.T for p in clouds]
    low = np.array([p.min(0) for p in projected])
    high = np.array([p.max(0) for p in projected])
    sizes = high-low
    centers = (high+low)/2
    lo, hi = low.min(0), high.max(0)
    width, height = (hi-lo)[1:]
    body = int(np.argmax(sizes[:, 1]*sizes[:, 2]))
    mid = centers[body, 0]
    hinge = np.asarray(hinge_world) @ tangent
    free = max((lo[1], hi[1]), key=lambda v: abs(v-hinge))
    hardware = [i for i, (n, t, z) in enumerate(sizes)
                if abs(centers[i, 1]-free) < .45*width
                and abs(centers[i, 1]-free) < abs(centers[i, 1]-hinge)
                and .2*height < centers[i, 2]-lo[2] < .75*height
                and z < .35*height and t < .55*width and n > .003]
    combined, integrated, levers, vertical, compact, transverse = [], [], [], [], [], []
    for i in hardware:
        n, t, z = sizes[i]
        points = projected[i]
        if n > .065 and t > .08 and t > 1.5*z and z < .12 and low[i, 0] < mid-.01 and high[i, 0] > mid+.01:
            combined.append(i)
        if z > .12 and t > .075 and n > .025:
            edge = points[(points[:, 2] < low[i, 2]+.2*z) | (points[:, 2] > high[i, 2]-.2*z)]
            inner = points[(points[:, 2] > low[i, 2]+.2*z) & (points[:, 2] < high[i, 2]-.2*z)]
            if len(edge) and len(inner) and (inner[:, 1].max() > edge[:, 1].max()+.02 or inner[:, 1].min() < edge[:, 1].min()-.02):
                integrated.append(i)
        if t > .06 and t > 1.4*z and z < .12 and n > .001:
            levers.append(i)
        if z > .12 and z > 2*t:
            vertical.append(i)
        if .12 < z < .16 and .1 < t < .2 and n > .025:
            compact.append(i)
        if n > .08 and n > 1.5*t and z < .12:
            transverse.append(i)
    choices = [(combined, 'paired_handles_share_one_mesh'), (integrated, 'lever_and_backplate_share_mesh'),
               (levers, 'separate_lever_mesh_axis_not_resolved'), (vertical, 'vertical_hardware_no_horizontal_press_lever'),
               (compact, 'compact_multiple_hardware_features'), (transverse, 'hardware_long_axis_not_in_leaf_tangent')]
    selected, category = next(((indices, name) for indices, name in choices if indices),
                              (hardware, 'hardware_shape_requires_further_review'))
    evidence = [dict(mesh_index=i, source_prim=source_paths[i], size_normal_tangent_z_m=sizes[i].tolist(),
                     bounds_in_measurement_frame_m=[low[i].tolist(), high[i].tolist()]) for i in selected]
    return dict(category=category, explanation_zh=EXPLANATIONS[category], evidence=evidence,
                hardware_mesh_count=len(hardware), measurement_basis_world=basis.tolist(),
                source_handle_absence_confirmed=False, source_leaf_handle_merge_confirmed=False,
                classification_is_geometry_inference=True, authored_body_membership_verified=False,
                asset_declared_impossible=False)
