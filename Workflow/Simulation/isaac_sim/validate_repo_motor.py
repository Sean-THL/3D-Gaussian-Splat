"""Finite native PhysX/source-RK4 trajectory check, run only inside Isaac.

This checks native coupling against the supplied numerical model, not hardware.
PhysX and RK4 use different discrete integrators, so agreement is tolerance-based.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from Workflow.Simulation.figs.dynamics import State
from Workflow.Simulation.figs.motor_model import MotorQuadrotor


def validate_repo_motor(vehicle,config):
    initial=State(np.array([0.,0.,1.5]),np.zeros(3),Rotation.identity(),np.zeros(3))
    vehicle.initialize_state(initial)
    reference=MotorQuadrotor(config['vehicle'],config['vehicle'],config['geometric_controller'])
    expected=reference.initialize_motor_state(initial)
    h=1/config['physics_hz'];actual=vehicle.read_state()
    command=np.array([.15,-.1,.2]);thrust=config['vehicle']['mass_kg']*config['vehicle']['gravity_m_s2']
    for _ in range(round(1/h)):
        expected=reference.step(expected,thrust,command,h)
        actual=vehicle.step(actual,thrust,command,h)
    errors=dict(position_m=float(np.linalg.norm(actual.position-expected.position)),
        velocity_m_s=float(np.linalg.norm(actual.velocity-expected.velocity)),
        orientation_rad=float(np.linalg.norm((expected.orientation.inv()*actual.orientation).as_rotvec())),
        body_rates_rad_s=float(np.linalg.norm(actual.body_rates-expected.body_rates)),
        motor_speed_rad_s=float(np.max(abs(actual.motor_speeds_rad_s-expected.motor_speeds_rad_s))))
    limits=dict(position_m=.03,velocity_m_s=.03,orientation_rad=.03,body_rates_rad_s=.03,motor_speed_rad_s=5.)
    return dict(errors=errors,limits=limits,passed=all(np.isfinite(v) and v<=limits[k] for k,v in errors.items()),
        note='1 s identical thrust/body-rate commands on PhysX/motor loads vs source RK4/motors. Numerical-coupling check, not real-airframe validation.')
