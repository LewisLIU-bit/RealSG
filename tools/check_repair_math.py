"""Check proposed repair equations on synthetic examples; no real-data repair.
No models, APIs, training or dataset writes.
"""
from pathlib import Path
import json,hashlib,numpy as np
# Numerical checks for the proposed repair mathematics; synthetic, no real-world claims.
r=Path(__file__).resolve().parents[1];out=r/'docs/restoration/reset_repair_math_check.json'
def skew(p):
 x,y,z=p;return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
def rot(w):
 a=np.linalg.norm(w);W=skew(w)
 return np.eye(3)+W if a<1e-14 else np.eye(3)+np.sin(a)/a*W+(1-np.cos(a))/a**2*(W@W)
# r=n^T(R Exp(w) (p+v) + t - q), right perturbation to first order.
p=np.array([.2,-.3,1.7]);q=np.array([.1,.2,1.6]);n=np.array([.3,.4,.5]);n/=np.linalg.norm(n)
R=rot(np.array([.1,-.2,.05]));t=np.array([.02,-.01,.03])
f=lambda x: float(n@(R@(rot(x[3:])@p+x[:3])+t-q))
analytic=n@R@np.column_stack([np.eye(3),-skew(p)])
eps=1e-6;fd=np.array([(f(np.eye(6)[i]*eps)-f(-np.eye(6)[i]*eps))/(2*eps) for i in range(6)])
assert np.max(abs(fd-analytic))<1e-8
A=np.array([[1.],[1.]]);B=np.array([[1.],[0.]]);residual=np.array([.06,.02]);P=np.eye(2)-B@np.linalg.pinv(B)
pose=-np.linalg.solve(A.T@P@A,A.T@P@residual);bias=-np.linalg.pinv(B)@(residual+A@pose)
full=-np.linalg.solve(np.column_stack([A,B]),residual)
assert np.allclose(np.r_[pose,bias],full)
pose_only=-np.linalg.lstsq(A,residual,rcond=None)[0]
assert np.linalg.matrix_rank((np.eye(1)-np.ones((1,1)))@np.ones((1,1)))==0
c=.1;e=.03;s=c*c/(e+c*c)
obj=lambda v:v*v*e+c*c*(v-1)**2
dswitch=(obj(s+eps)-obj(s-eps))/(2*eps)
assert abs(dswitch)<1e-10
result={'kind':'synthetic_mathematical_validation_not_acquisition_repair_or_performance_evidence','pose_jacobian_max_abs_error':float(np.max(abs(fd-analytic))),'conditional_pose_update_m':float(pose[0]),'depth_bias_update_m':float(bias[0]),'pose_only_update_m':float(pose_only[0]),'full_system_agrees':True,'single_surface_pose_bias_unidentifiable':True,'switch_stationarity_finite_difference':float(dswitch),'important_limit':'No repair implementation or real ZED input was executed. No accuracy or novelty established.'}
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
