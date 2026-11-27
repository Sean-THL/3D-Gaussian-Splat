"""Source-equation parity, motor integration and native force wiring (no Isaac)."""
import copy,json
from pathlib import Path
import unittest
from unittest.mock import Mock
import numpy as np
from scipy.integrate import quad_vec
from scipy.spatial.transform import Rotation
from Workflow.Simulation.figs.dynamics import State
from Workflow.Simulation.figs.motor_model import motor_parameters
from Workflow.Simulation.isaac_sim.repo_motor_forces import RepoMotorForces,external_loads
from Workflow.Simulation.isaac_sim.native_motor_backend import NativeMotorQuadrotor
from Workflow.Simulation.third_party.dev_quad_control import quadrotor as source
from Workflow.Simulation.randomization import sample_episode

HERE=Path(__file__).resolve().parents[1]
CONFIG=json.loads((HERE/'configs/isaac_motor_nmpc.json').read_text())


class MotorForceTests(unittest.TestCase):
    def test_instantaneous_loads_match_seven_independent_source_cases(self):
        fixtures=json.loads((HERE/'third_party/dev_quad_control/fixtures/deployed_reference.json').read_text())
        for case in fixtures['cases']:
            with self.subTest(case=case['name']):
                p=source.VehicleParameters(**case['vehicle']);s=source.State.unpack(case['state'])
                dot=(np.clip(case['plant_command'],0,p.max_motor_speed)-s.motor_speed)/p.motor_time_constant
                force,moment=external_loads(p,s.rotation,s.velocity,s.angular_velocity,s.motor_speed,s.motor_speed**2,dot,np.array(case['wind']),np.array(case['external_force']))
                expected=np.array(case['derivative'])
                np.testing.assert_allclose(force/p.mass-[0,0,p.gravity],expected[3:6],rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose((moment-np.cross(s.angular_velocity,np.array(p.inertia)*s.angular_velocity))/np.array(p.inertia),expected[15:18],rtol=1e-12,atol=1e-12)

    def test_confirmed_mass_hover_no_double_gravity_and_body_unchanged(self):
        self.assertEqual(CONFIG['vehicle']['mass_kg'],.87)
        model=RepoMotorForces(CONFIG['vehicle'],CONFIG['vehicle'],CONFIG['geometric_controller'])
        state=State(np.array([1.,2.,1.2]),np.zeros(3),Rotation.identity(),np.zeros(3))
        before=state.position.copy();loads=model.advance(state,.87*9.81,[0,0,0],.005)
        np.testing.assert_allclose(loads.force_world_n,[0,0,.87*9.81],atol=1e-12)
        np.testing.assert_allclose(loads.torque_body_nm,[0,0,0],atol=1e-12)
        np.testing.assert_array_equal(state.position,before)
        np.testing.assert_allclose(loads.force_world_n/.87-[0,0,9.81],0,atol=1e-12)

    def test_exact_motor_averages_match_continuous_source_load_integral(self):
        config=copy.deepcopy(CONFIG['vehicle']);config['wind_velocity_m_s']=[.2,-.1,0.]
        config['acceleration_disturbance_m_s2']=[.03,-.02,.01]
        model=RepoMotorForces(config,CONFIG['vehicle'],CONFIG['geometric_controller']);p=model.parameters
        state=State(np.array([0,0,1.2]),np.array([.3,-.2,.1]),Rotation.from_euler('xyz',[.1,-.2,.3]),np.array([.2,-.1,.3]))
        initial=model.motor_speeds.copy();dt=.005
        loads=model.advance(state,p.mass*p.gravity*1.1,[.3,.1,.2],dt);target=loads.target_motor_speeds_rad_s
        def at_time(t):
            speed=target+(initial-target)*np.exp(-t/p.motor_time_constant)
            dot=(target-speed)/p.motor_time_constant
            f,m=external_loads(p,state.orientation.as_matrix(),state.velocity,state.body_rates,speed,speed**2,dot,model.wind,model.external_force)
            return np.r_[f,m]
        integral,_=quad_vec(at_time,0,dt,epsabs=1e-12,epsrel=1e-12)
        np.testing.assert_allclose(np.r_[loads.force_world_n,loads.torque_body_nm],integral/dt,atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(loads.motor_speeds_rad_s,target+(initial-target)*np.exp(-dt/p.motor_time_constant),atol=1e-12)

    def test_native_step_applies_world_loads_and_steps_physx_once_mock_only(self):
        body=Mock();r=Rotation.from_euler('y',.2);q=r.as_quat()
        body.get_world_pose.return_value=(np.array([0.,0.,1.2]),np.r_[q[3],q[:3]])
        body.get_linear_velocity.return_value=np.zeros(3);body.get_angular_velocity.return_value=np.zeros(3)
        world=Mock();world.get_physics_dt.return_value=.005
        plant=NativeMotorQuadrotor.__new__(NativeMotorQuadrotor)
        plant.body=body;plant.world=world;plant.view=Mock()
        plant.motor_model=RepoMotorForces(CONFIG['vehicle'],CONFIG['vehicle'],CONFIG['geometric_controller'])
        plant.actual_thrust=.87*9.81
        state=plant.read_state();result=plant.step(state,.87*9.81,[0,.1,0],.005)
        world.step.assert_called_once_with(render=False)
        body.set_world_pose.assert_not_called();body.set_linear_velocity.assert_not_called()
        applied=plant.view.apply_forces_and_torques_at_pos.call_args.kwargs
        self.assertTrue(applied['is_global']);self.assertGreater(applied['forces'][0,0],0)
        self.assertEqual(result.motor_speeds_rad_s.shape,(4,))
        self.assertFalse(np.allclose(result.motor_speeds_rad_s,np.full(4,plant.motor_model.parameters.hover_motor_speed)))

    def test_motor_randomization_preserves_confirmed_nominal_configuration(self):
        config=copy.deepcopy(CONFIG);config['randomization']['enabled']=True
        task,actual,metadata=sample_episode(config,np.random.default_rng(42))
        self.assertEqual(config['vehicle']['mass_kg'],.87)
        self.assertNotEqual(actual['mass_kg'],.87)
        self.assertIn('motor_time_constant_s',actual)
        model=RepoMotorForces(actual,config['vehicle'],config['geometric_controller'])
        self.assertEqual(model.nominal.mass,.87)
        self.assertEqual(model.parameters.mass,actual['mass_kg'])
        for bad in [0,-.01,float('nan')]:
            with self.assertRaises(ValueError):
                model.advance(State(np.array([0,0,1.2]),np.zeros(3),Rotation.identity()),8,[0,0,0],bad)


if __name__=='__main__':unittest.main()
