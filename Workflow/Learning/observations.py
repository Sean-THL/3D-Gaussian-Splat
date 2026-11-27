"""Shared training/deployment observation contract; no privileged state inputs."""
import numpy as np

HISTORY=3
IMAGE_WH=(160,90)
REFERENCE_INDICES=(0,5,10,20)
FEATURE_SIZE=HISTORY*3+len(REFERENCE_INDICES)*12
SPEC=dict(schema_version=1,history_frames=HISTORY,image_wh=list(IMAGE_WH),history_dt_s=.05,
    reference_indices=list(REFERENCE_INDICES),feature_size=FEATURE_SIZE,
    student_inputs=['RGB history','Vicon/world position history','future reference p/v/a/yaw/yaw-rate'],
    excluded=['actual velocity','actual attitude','actual body rates','motor states','sampled dynamics parameters'],
    action='thrust N along body +Z; body XYZ rates rad/s')


def vector_features(positions,references):
    positions=np.asarray(positions,dtype=np.float32);refs=np.asarray(references,dtype=np.float32)
    if positions.shape!=(HISTORY,3) or refs.shape!=(21,11):raise ValueError('Observation history/reference shape mismatch')
    if not np.isfinite(positions).all() or not np.isfinite(refs).all():raise ValueError('Nonfinite student observation')
    selected=refs[list(REFERENCE_INDICES)]
    trajectory=np.column_stack([selected[:,:3]-positions[-1],selected[:,3:9],np.sin(selected[:,9]),np.cos(selected[:,9]),selected[:,10]])
    return np.r_[positions.ravel(),trajectory.ravel()].astype(np.float32)


def encode_action(thrust,rates,mass,gravity,rate_limit):
    return np.r_[float(thrust)/(mass*gravity)-1.,np.asarray(rates)/rate_limit].astype(np.float32)


def decode_action(values,mass,gravity,rate_limit,thrust_limit):
    values=np.asarray(values,dtype=float)
    if values.shape!=(4,) or not np.isfinite(values).all():raise ValueError('Invalid student action')
    thrust=float(np.clip((values[0]+1)*mass*gravity,0,thrust_limit))
    rates=np.clip(values[1:]*rate_limit,-rate_limit,rate_limit)
    return thrust,rates
