"""Fused kinematic command pullback using the deployed one-tick arm DLS."""
import warp as wp
from legged_gym.utils.ee_steady_inverse_kernel import V6,M6,_fk,_spd_solve,_orientation_error


@wp.func
def controller_delta(jac: M6, error: V6, arm: V6, lower: V6, upper: V6, damping: wp.float64):
    free=V6(wp.float64(1.0));delta=V6();lo=V6();hi=V6()
    for i in range(6):
        lo[i]=lower[i]+wp.float64(.001)-arm[i]
        hi[i]=upper[i]-wp.float64(.001)-arm[i]
    for _iteration in range(7):
        normal=M6();rhs=V6();residual=error
        for axis in range(6):
            for j in range(6):
                if free[j]==wp.float64(0.0):residual[axis]=residual[axis]-jac[axis,j]*delta[j]
        for i in range(6):
            if free[i]>wp.float64(0.0):
                for axis in range(6):rhs[i]=rhs[i]+jac[axis,i]*residual[axis]
                for j in range(6):
                    if free[j]>wp.float64(0.0):
                        for axis in range(6):normal[i,j]=normal[i,j]+jac[axis,i]*jac[axis,j]
                normal[i,i]=normal[i,i]+damping*damping
            else:normal[i,i]=wp.float64(1.0)
        candidate=_spd_solve(normal,rhs);violated=False
        for i in range(6):
            if free[i]>wp.float64(0.0):
                if candidate[i]<lo[i]:delta[i]=lo[i];free[i]=wp.float64(0.0);violated=True
                elif candidate[i]>hi[i]:delta[i]=hi[i];free[i]=wp.float64(0.0);violated=True
        if not violated:
            for i in range(6):
                if free[i]>wp.float64(0.0):delta[i]=candidate[i]
            break
    return delta


@wp.kernel
def recover(roots:wp.array2d(dtype=wp.float64),initial:wp.array2d(dtype=wp.float64),
            positions:wp.array2d(dtype=wp.float64),orientations:wp.array2d(dtype=wp.float64),
            limits:wp.array2d(dtype=wp.float64),speed:wp.array(dtype=wp.float64),
            dt:wp.float64,damping:wp.float64,orientation_gain:wp.float64,capacity:int,
            out_p:wp.array3d(dtype=wp.float64),out_q:wp.array3d(dtype=wp.float64),
            out_j:wp.array3d(dtype=wp.float64),length:wp.array(dtype=wp.int64),
            success:wp.array(dtype=wp.bool)):
    row=wp.tid();base=wp.vec3d(roots[row,0],roots[row,1],roots[row,2])
    base_q=wp.normalize(wp.quatd(roots[row,4],roots[row,5],roots[row,6],roots[row,3]))
    arm=V6();lower=V6();upper=V6()
    for j in range(6):arm[j]=initial[row,j];lower[j]=limits[j,0];upper[j]=limits[j,1]
    target,target_q,jac=_fk(base,base_q,arm)
    start=wp.vec3d(positions[row,0],positions[row,1],positions[row,2])
    start_q=wp.normalize(wp.quatd(orientations[row,1],orientations[row,2],orientations[row,3],orientations[row,0]))
    if wp.dot(start_q,target_q)<wp.float64(0.0):target_q=-target_q
    angle=wp.float64(2.0)*wp.acos(wp.clamp(wp.abs(wp.dot(start_q,target_q)),wp.float64(0.0),wp.float64(1.0)))
    pull=wp.max(1,wp.max(int(wp.ceil(wp.length(target-start)/wp.float64(.003))),int(wp.ceil(angle/wp.float64(.025)))))
    length[row]=wp.int64(0);success[row]=False
    for tick in range(capacity):
        alpha=wp.min(wp.float64(tick)/wp.float64(pull),wp.float64(1.0))
        point=start+alpha*(target-start);quat=wp.quat_slerp(start_q,target_q,alpha)
        if tick>0:
            actual,actual_q,jac=_fk(base,base_q,arm);orientation=_orientation_error(quat,actual_q)
            offset=point-actual
            error=V6(offset[0],offset[1],offset[2],orientation_gain*orientation[0],orientation_gain*orientation[1],orientation_gain*orientation[2])
            delta=controller_delta(jac,error,arm,lower,upper,damping)
            for j in range(6):arm[j]=wp.clamp(arm[j]+wp.clamp(delta[j],-speed[j]*dt,speed[j]*dt),lower[j],upper[j])
        for axis in range(3):out_p[row,tick,axis]=point[axis]
        out_q[row,tick,0]=quat[3]
        for axis in range(3):out_q[row,tick,axis+1]=quat[axis]
        for j in range(6):out_j[row,tick,j]=arm[j]
        length[row]=wp.int64(tick+1)
        if tick>=pull:
            actual,actual_q,jac=_fk(base,base_q,arm);rotation=_orientation_error(quat,actual_q)
            if wp.length(actual-point)<=wp.float64(.0001) and wp.length(wp.vec3d(rotation[0],rotation[1],rotation[2]))<=wp.float64(.00001):
                success[row]=True
                break
