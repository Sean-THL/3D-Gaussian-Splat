"""Visual deployment contract and a separate privileged diagnostic contract."""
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

# Diagnostic only. The deployable visual observation schema above is unchanged.
FULL_STATE_FEATURE_SIZE=FEATURE_SIZE+20
FULL_STATE_SPEC=dict(SPEC,schema_version=2,feature_size=FULL_STATE_FEATURE_SIZE,
    observation_mode='full_state',diagnostic_only=True,
    student_inputs=SPEC['student_inputs']+['actual velocity','body-to-world rotation matrix',
        'actual body rates','actual rotor speeds / nominal hover speed','actual thrust / nominal weight'],
    excluded=['sampled dynamics parameters','expert actions','expert solver state'])


def observation_spec(mode):
    if mode=='visual':return SPEC
    if mode=='full_state':return FULL_STATE_SPEC
    raise ValueError('Unknown observation mode')


def full_state_features(base,velocity,quaternion,body_rates,motors,thrust,vehicle):
    """Append current physical state only; no target actions or future state."""
    from scipy.spatial.transform import Rotation
    base=np.asarray(base,dtype=np.float32)
    velocity=np.asarray(velocity,dtype=float);quaternion=np.asarray(quaternion,dtype=float)
    body_rates=np.asarray(body_rates,dtype=float);motors=np.asarray(motors,dtype=float)
    if (base.shape!=(FEATURE_SIZE,) or velocity.shape!=(3,) or quaternion.shape!=(4,)
            or body_rates.shape!=(3,) or motors.shape!=(4,)):
        raise ValueError('Invalid full-state observation shape')
    values=np.r_[base,velocity,quaternion,body_rates,motors,thrust]
    if not np.isfinite(values).all() or abs(np.linalg.norm(quaternion)-1)>1e-5:
        raise ValueError('Nonfinite full-state observation or invalid quaternion')
    if np.any(motors<0) or thrust<0:raise ValueError('Negative rotor speed or thrust')
    weight=vehicle['mass_kg']*vehicle['gravity_m_s2']
    hover=np.sqrt(weight/(4*vehicle['motor_thrust_coefficient']))
    return np.r_[base,velocity,Rotation.from_quat(quaternion).as_matrix().ravel(),
                 body_rates,motors/hover,thrust/weight].astype(np.float32)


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
