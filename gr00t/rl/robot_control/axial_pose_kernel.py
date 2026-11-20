"""GPU constrained joint/axial IK, one continuous optimization per 4D tuple.

Shares exact FK, pose errors and bounded active-set QP with the standard IK.
The seventh unknown is the axial coordinate; there is no axial sample bank.
"""
import warp as wp
from legged_gym.utils.ee_steady_inverse_kernel import _fk, _orientation_error, V6, ZERO
wp.set_module_options({"enable_backward":False,"fast_math":False})
V7=wp.types.vector(length=7,dtype=wp.float64)
M7=wp.types.matrix(shape=(7,7),dtype=wp.float64)
@wp.func
def _spd_solve7(matrix: M7, rhs: V7):
    lower = M7()
    for row in range(7):
        for column in range(row + 1):
            value = matrix[row, column]
            for inner in range(column):
                value = value - lower[row, inner] * lower[column, inner]
            if row == column:
                lower[row, column] = wp.sqrt(wp.max(value, wp.float64(1.0e-12)))
            else:
                lower[row, column] = value / lower[column, column]
    forward = V7()
    for row in range(7):
        value = rhs[row]
        for column in range(row):
            value = value - lower[row, column] * forward[column]
        forward[row] = value / lower[row, row]
    solution = V7()
    for index in range(7):
        row = 6 - index
        value = forward[row]
        for column in range(row + 1, 7):
            value = value - lower[column, row] * solution[column]
        solution[row] = value / lower[row, row]
    return solution


@wp.func
def _constrained_delta7(jacobian: M7, error: V7, arm: V7,
                       lower: V7, upper: V7, damping: wp.float64):
    normal, rhs = M7(), V7()
    lo, hi, delta, active = V7(), V7(), V7(), V7()
    for i in range(7):
        lo[i] = lower[i] + wp.where(i < 6, wp.float64(0.001), wp.float64(0.0)) - arm[i]
        hi[i] = upper[i] - wp.where(i < 6, wp.float64(0.001), wp.float64(0.0)) - arm[i]
        delta[i] = wp.clamp(wp.float64(0.0), lo[i], hi[i])
        for row in range(7):
            rhs[i] = rhs[i] + jacobian[row, i] * error[row]
            for j in range(7):
                normal[i, j] = normal[i, j] + jacobian[row, i] * jacobian[row, j]
        normal[i, i] = normal[i, i] + damping * damping
    # Feasible active-set steps activate the first blocking bound. Active
    # bounds can be released when their gradient violates the KKT sign.
    for iteration in range(64):
        reduced, residual = M7(), V7()
        for i in range(7):
            if active[i] == wp.float64(0.0):
                residual[i] = rhs[i]
                for j in range(7):
                    if active[j] == wp.float64(0.0):
                        reduced[i, j] = normal[i, j]
                    else:
                        residual[i] = residual[i] - normal[i, j] * delta[j]
            else:
                reduced[i, i] = wp.float64(1.0)
        candidate = _spd_solve7(reduced, residual)
        fraction = wp.float64(1.0)
        blocker = int(-1)
        side = wp.float64(0.0)
        for i in range(7):
            if active[i] == wp.float64(0.0):
                direction = candidate[i] - delta[i]
                bound_fraction = wp.float64(1.0)
                bound_side = wp.float64(0.0)
                if candidate[i] < lo[i]:
                    bound_fraction = (lo[i] - delta[i]) / direction
                    bound_side = wp.float64(-1.0)
                elif candidate[i] > hi[i]:
                    bound_fraction = (hi[i] - delta[i]) / direction
                    bound_side = wp.float64(1.0)
                if bound_fraction < fraction:
                    fraction = wp.max(wp.float64(0.0), bound_fraction)
                    blocker = i
                    side = bound_side
        for i in range(7):
            if active[i] == wp.float64(0.0):
                delta[i] = wp.clamp(delta[i] + fraction * (candidate[i] - delta[i]), lo[i], hi[i])
        if blocker >= 0:
            active[blocker] = side
            if side < wp.float64(0.0):
                delta[blocker] = lo[blocker]
            else:
                delta[blocker] = hi[blocker]
        else:
            release = int(-1)
            violation = wp.float64(1.0e-10)
            for i in range(7):
                if active[i] != wp.float64(0.0):
                    gradient = -rhs[i]
                    for j in range(7):
                        gradient = gradient + normal[i, j] * delta[j]
                    if active[i] * gradient > violation:
                        violation = active[i] * gradient
                        release = i
            if release < 0:
                break
            active[release] = wp.float64(0.0)
    return delta



@wp.kernel
def axial_inverse_kernel(
    intercepts:wp.array2d(dtype=wp.float64),
    retreats:wp.array2d(dtype=wp.float64),
    orientations:wp.array2d(dtype=wp.float64),
    roots:wp.array2d(dtype=wp.float64),
    initial:wp.array2d(dtype=wp.float64),
    limits:wp.array3d(dtype=wp.float64),
    axial_bounds:wp.array2d(dtype=wp.float64),
    solved_axial:wp.array(dtype=wp.float64),
    solved_joints:wp.array2d(dtype=wp.float64),
    residuals:wp.array2d(dtype=wp.float64),
    iteration_counts:wp.array(dtype=wp.int32),
):
    row=wp.tid()
    base=wp.vec3d(roots[row,0],roots[row,1],roots[row,2])
    base_q=wp.normalize(wp.quatd(roots[row,4],roots[row,5],roots[row,6],roots[row,3]))
    zero=wp.vec3d(intercepts[row,0],intercepts[row,1],intercepts[row,2])
    retreat=wp.vec3d(retreats[row,0],retreats[row,1],retreats[row,2])
    desired_q=wp.normalize(wp.quatd(orientations[row,1],orientations[row,2],orientations[row,3],orientations[row,0]))
    value,lower,upper=V7(),V7(),V7()
    arm=V6()
    for j in range(6):
        value[j]=initial[row,j]
        arm[j]=value[j]
        lower[j]=limits[row,j,0]
        upper[j]=limits[row,j,1]
    lower[6]=axial_bounds[row,0]
    upper[6]=axial_bounds[row,1]
    value[6]=lower[6]
    start,start_q,jac=_fk(base,base_q,arm)
    if wp.dot(start_q,desired_q)<wp.float64(0.0):desired_q=-desired_q
    target_near=zero-retreat*lower[6]
    angle=wp.float64(2.0)*wp.acos(wp.clamp(wp.abs(wp.dot(start_q,desired_q)),wp.float64(0.0),wp.float64(1.0)))
    count=wp.max(1,wp.max(int(wp.ceil(wp.length(target_near-start)/wp.float64(.03))),int(wp.ceil(angle/wp.float64(.15)))))
    used=int(0)
    for waypoint in range(1,count+1):
        fraction=wp.float64(waypoint)/wp.float64(count)
        quat=wp.normalize(start_q+fraction*(desired_q-start_q))
        for iteration in range(60):
            for j in range(6):arm[j]=value[j]
            position,orientation,jacobian=_fk(base,base_q,arm)
            point=start+fraction*(target_near-start)-fraction*retreat*(value[6]-lower[6])
            offset=point-position
            rotation_error=_orientation_error(quat,orientation)
            vector=wp.vec3d(rotation_error[0],rotation_error[1],rotation_error[2])
            skew=wp.mat33d(ZERO,-vector[2],vector[1],vector[2],ZERO,-vector[0],-vector[1],vector[0],ZERO)
            weighted,error=M7(),V7()
            for i in range(3):
                error[i]=wp.float64(2.5)*offset[i]
                error[i+3]=vector[i]
                weighted[i,6]=wp.float64(2.5)*fraction*retreat[i]
                for j in range(6):
                    weighted[i,j]=wp.float64(2.5)*jacobian[i,j]
                    v=rotation_error[3]*jacobian[i+3,j]
                    for k in range(3):v=v+skew[i,k]*jacobian[k+3,j]
                    weighted[i+3,j]=wp.float64(.5)*v
            # Lexicographic intent: solve the pose, then minimize axial retreat.
            # This tiny regularizer chooses along the redundant solution branch;
            # final caller still applies the unchanged 4mm/1e-4 pose gates.
            weighted[6,6]=wp.float64(.0001)
            error[6]=wp.float64(.0001)*(lower[6]-value[6])
            delta=_constrained_delta7(weighted,error,value,lower,upper,wp.float64(.000001))
            value=value+delta
            used+=1
            if wp.length(delta)<wp.float64(1.e-10):break
    for j in range(6):
        arm[j]=value[j]
        solved_joints[row,j]=value[j]
    position,orientation,jacobian=_fk(base,base_q,arm)
    point=zero-retreat*value[6]
    rotation_error=_orientation_error(desired_q,orientation)
    solved_axial[row]=value[6]
    residuals[row,0]=wp.length(point-position)
    residuals[row,1]=wp.length(wp.vec3d(rotation_error[0],rotation_error[1],rotation_error[2]))
    iteration_counts[row]=used
