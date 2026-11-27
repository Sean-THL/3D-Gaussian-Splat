"""Repository motor forces coupled to native PhysX body integration."""
import numpy as np
from Workflow.Simulation.isaac_sim.native_backend import NativeQuadrotor
from Workflow.Simulation.isaac_sim.repo_motor_forces import RepoMotorForces


class NativeMotorQuadrotor(NativeQuadrotor):
    physics_backend='isaac_physx_repo_motor'

    def __init__(self,config,nominal_config,gains,world):
        # Reuse only USD rigid-body authoring, reset and state reads. Its old
        # response-model step is never called for this backend.
        super().__init__(config,world)
        self.motor_model=RepoMotorForces(config,nominal_config,gains)
        self.parameters=self.motor_model.parameters
        self.rate_limit=self.motor_model.rate_limit
        self.thrust_limit=self.motor_model.thrust_limit
        self.actual_thrust=self.motor_model.actual_thrust

    @property
    def motor_saturation_steps(self):return self.motor_model.motor_saturation_steps

    def initialize_state(self,state):
        super().initialize_state(state)
        if state.body_rates is not None:self.body.set_angular_velocity(state.orientation.apply(state.body_rates))
        self.motor_model.reset();self.actual_thrust=self.motor_model.actual_thrust

    def read_state(self):
        state=super().read_state()
        state.motor_speeds_rad_s=self.motor_model.motor_speeds.copy()
        return state

    def step(self,state,thrust_n,body_rates,dt):
        if not np.isclose(dt,self.world.get_physics_dt()):raise ValueError('Motor dt must match native physics dt')
        actual=self.read_state()
        loads=self.motor_model.advance(actual,thrust_n,body_rates,dt)
        self.view.apply_forces_and_torques_at_pos(
            forces=np.asarray([loads.force_world_n],dtype=np.float32),
            torques=np.asarray([actual.orientation.apply(loads.torque_body_nm)],dtype=np.float32),is_global=True)
        self.world.step(render=False)
        self.actual_thrust=loads.aerodynamic_thrust_n
        result=self.read_state();self.actual_rates=result.body_rates.copy()
        return result
