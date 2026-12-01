"""Expert-target separation, supervision hysteresis and train-only collection."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from Workflow.Learning.dagger import Supervisor,training_seeds_only,audit_dagger_episode
from Workflow.Learning.data import EpisodeDataset


class DaggerTests(unittest.TestCase):
    def test_supervisor_hysteresis_and_training_seed_isolation(self):
        settings=dict(expert_probability=0.,enter_error_m=.12,exit_error_m=.04,enter_speed_m_s=.5,
            exit_speed_m_s=.2,enter_tilt_rad=.4,exit_tilt_rad=.1,minimum_altitude_m=.6,minimum_hold_s=.5)
        s=Supervisor(settings);rng=np.random.default_rng(1)
        self.assertEqual(s.choose(0,.13,.1,0,1.2,rng),'expert_safety')
        self.assertEqual(s.choose(.1,.03,.1,0,1.2,rng),'expert_safety')
        self.assertEqual(s.choose(.6,.03,.1,0,1.2,rng),'student')
        record=dict(splits=dict(train=[1],validation=[2],test=[3]))
        training_seeds_only(record,[1])
        for seeds in ([2],[3],[1,1],[]):
            with self.assertRaises(ValueError):training_seeds_only(record,seeds)

    def test_supervised_target_is_expert_even_when_student_action_was_executed(self):
        with tempfile.TemporaryDirectory() as tmp:
            v=Path(tmp);f=v/'episode';f.mkdir();image=f/'rgb.png';Image.new('RGB',(4,4),'white').save(image)
            vehicle=dict(mass_kg=.87,gravity_m_s2=9.81,max_body_rate_rad_s=4.)
            (v/'config.json').write_text(json.dumps(dict(vehicle=vehicle)))
            ref=np.zeros((21,11));ref[:,2]=1.
            expert=[9.,.1,0.,0.];student=[5.,-.3,0.,0.]
            row=dict(time_s=0.,image_time_s=0.,image='rgb.png',image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                action_type='thrust_body_rates',solver=dict(status='solved'),position_m=[0,0,1],velocity_m_s=[0,0,0],
                quaternion_xyzw=[0,0,0,1],reference_horizon=ref.tolist(),horizon_dt_s=.05,
                action_thrust_n=expert[0],action_body_rates_rad_s=expert[1:],
                dagger=dict(label_source='nmpc',student_checkpoint_sha256='fixture',expert_action=expert,student_action=student,
                    executed_action=student,executed_source='student',previous_executed_action=[8.5,0,0,0],next_position_m=[0,0,1]))
            (f/'dataset_metadata.json').write_text(json.dumps(dict(collection_kind='dagger_expert_labeled',dagger=dict(student_checkpoint_sha256='fixture'),
                action_limits=dict(max_thrust_n=22.,max_body_rate_rad_s=4.),control_dt_s=.05,image_resolution_wh=[4,4],physics_backend='dev_quad_motor_rk4')))
            (f/'dataset_count.json').write_text(json.dumps(dict(samples=1)))
            path=f/'rgb_actions.jsonl'
            def write():path.write_text(json.dumps(row)+'\n')
            write();result=audit_dagger_episode(f);self.assertEqual(result['executed_counts']['student'],1)
            index=dict(splits=dict(train=[dict(folder='episode',seed=1,episode_id='dagger_fixture',jsonl_sha256=hashlib.sha256(path.read_bytes()).hexdigest())]))
            dataset=EpisodeDataset(v,index,'train')
            self.assertAlmostEqual(float(dataset.actions[0,0]),9/(.87*9.81)-1,places=6)
            self.assertEqual(dataset.identities[0][0],'dagger_fixture')
            row['action_thrust_n']=student[0];write()
            with self.assertRaisesRegex(ValueError,'not the recorded expert'):audit_dagger_episode(f)
            row['action_thrust_n']=expert[0];row['dagger']['executed_source']='expert_safety';write()
            with self.assertRaisesRegex(ValueError,'source mismatch'):audit_dagger_episode(f)


if __name__=='__main__':unittest.main()
