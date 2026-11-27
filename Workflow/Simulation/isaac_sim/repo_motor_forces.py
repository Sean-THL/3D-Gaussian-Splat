"""Repository motor model as external loads for PhysX, without body integration.

PhysX owns p/v/R/Omega and gravity + rigid-body gyroscopic response. We own
four rotor speeds, aerodynamic thrust/moment, quadratic drag, rotor spin
momentum and rotor acceleration reaction. No RK4 body step is called here.
"""
from dataclasses import dataclass
import numpy as np
from Workflow.Simulation.figs.motor_model import motor_parameters
from Workflow.Simulation.third_party.dev_quad_control import quadrotor as source


def vector(value,size,name):
    result=np.asarray(value,dtype=float)
    if result.shape!=(size,) or not np.isfinite(result).all():
        raise ValueError(name+' must be a finite vector of size '+str(size))
    return result


def external_loads(vehicle,rotation,velocity,body_rates,mean_speeds,mean_squared_speeds,mean_speed_derivatives,wind,external_force):
    """World force excludes gravity; body torque excludes -Omega x J*Omega.

    Those two terms are already handled by PhysX. Rotor gyroscopic/reaction
    moments remain external loads; excluding those would change the source model.
    Instantaneous values recover the source derivative exactly. Time-averaged
    motor moments can also be supplied for a held physics interval.
    """
    allocation=source.allocation_matrix(vehicle)
    wrench=allocation@mean_squared_speeds
    air=velocity-wind;omega=body_rates;e3=np.array([0.,0.,1.]);direction=np.array([1.,1.,-1.,-1.])
    speed=np.sqrt(max(float(air@air),1e-24));spin=np.sqrt(max(float(omega@omega),1e-24))
    force=rotation[:,2]*wrench[0]-vehicle.linear_drag*speed*air+external_force
    rotor_momentum=vehicle.rotor_inertia*(direction@mean_speeds)*e3
    moment=wrench[1:]-vehicle.rotor_inertia*(direction@mean_speed_derivatives)*e3
    moment-=vehicle.angular_drag*spin*omega+np.cross(omega,rotor_momentum)
    return force,moment


@dataclass
class MotorLoads:
    force_world_n: np.ndarray
    torque_body_nm: np.ndarray
    requested_wrench_n_nm: np.ndarray
    target_motor_speeds_rad_s: np.ndarray
    motor_speeds_rad_s: np.ndarray
    aerodynamic_thrust_n: float


class RepoMotorForces:
    """Nominal rate control/allocation + sampled actual motor response/loads."""
    def __init__(self,actual_config,nominal_config,gains):
        self.parameters=motor_parameters(actual_config);self.nominal=motor_parameters(nominal_config)
        self.allocator=source.ControlAllocator(self.nominal)
        self.k_omega=float(gains.get('kOmega',.12))
        self.rate_limit=float(nominal_config.get('max_body_rate_rad_s',4.))
        self.thrust_limit=float(nominal_config.get('max_thrust_n',4*self.nominal.thrust_coefficient*self.nominal.max_motor_speed**2))
        if not np.isfinite([self.k_omega,self.rate_limit,self.thrust_limit]).all() or min(self.k_omega,self.rate_limit,self.thrust_limit)<=0:
            raise ValueError('Motor rate gain and command limits must be positive')
        self.wind=vector(actual_config.get('wind_velocity_m_s',[0.,0.,0.]),3,'wind')
        self.external_force=vector(actual_config.get('external_force_n',[0.,0.,0.]),3,'external force')
        self.external_force=self.external_force+self.parameters.mass*vector(actual_config.get('acceleration_disturbance_m_s2',[0.,0.,0.]),3,'acceleration bias')
        if self.parameters.hover_motor_speed>self.parameters.max_motor_speed:
            raise ValueError('Actual mass exceeds motor hover capacity')
        self.reset()

    def reset(self):
        self.motor_speeds=np.full(4,self.parameters.hover_motor_speed)
        self.actual_thrust=self.parameters.mass*self.parameters.gravity
        self.motor_saturation_steps=0
        self.last_target=self.motor_speeds.copy()

    def advance(self,state,thrust_n,commanded_rates,dt):
        rates=vector(commanded_rates,3,'commanded body rates')
        omega=np.zeros(3) if state.body_rates is None else vector(state.body_rates,3,'actual body rates')
        if not np.isfinite([dt,thrust_n]).all() or dt<=0:raise ValueError('Finite thrust and positive motor dt required')
        moment=self.k_omega*(np.clip(rates,-self.rate_limit,self.rate_limit)-omega)
        moment+=np.cross(omega,np.asarray(self.nominal.inertia)*omega)
        wrench=np.r_[np.clip(thrust_n,0,self.thrust_limit),moment]
        squared=self.allocator.inverse@wrench;nominal_target=self.allocator(wrench)
        target=np.clip(nominal_target,0,self.parameters.max_motor_speed)
        self.motor_saturation_steps+=int(np.any((squared<0)|(squared>self.nominal.max_motor_speed**2)) or np.any(target!=nominal_target))
        # Exact first-order rotor-speed solution under a held desired speed.
        # Integrating rotor moments over the interval reduces coupling error;
        # PhysX still integrates body motion itself using these averaged loads.
        tau=self.parameters.motor_time_constant
        one_minus=-np.expm1(-dt/tau);one_minus_squared=-np.expm1(-2*dt/tau)
        initial=self.motor_speeds.copy();delta=initial-target
        final=target+delta*(1-one_minus)
        average=target+delta*(tau/dt)*one_minus
        average_squared=target**2+2*target*delta*(tau/dt)*one_minus+delta**2*(tau/(2*dt))*one_minus_squared
        average_dot=(final-initial)/dt
        force,torque=external_loads(self.parameters,state.orientation.as_matrix(),vector(state.velocity,3,'velocity'),omega,
            average,average_squared,average_dot,self.wind,self.external_force)
        self.motor_speeds=final;self.last_target=target
        self.actual_thrust=float(source.allocation_matrix(self.parameters)[0]@(final**2))
        return MotorLoads(force,torque,wrench,target.copy(),final.copy(),self.actual_thrust)
