"""Student information boundary, causal histories and action-unit contracts."""
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from Workflow.Learning.observations import HISTORY,FEATURE_SIZE,vector_features,encode_action,decode_action
from Workflow.Learning.integrity import load_version,validate_config
from Workflow.Learning.prepare import prepare


class ObservationTests(unittest.TestCase):
    def test_diagnostic_actor_cannot_silently_run_without_physical_state(self):
        import torch
        from Workflow.Learning.evaluate import StudentActor
        from Workflow.Learning.policy import VisualPolicy
        from Workflow.Learning.observations import SPEC,FULL_STATE_SPEC,FULL_STATE_FEATURE_SIZE
        with self.assertRaisesRegex(ValueError,'schema'):
            StudentActor(dict(observation_mode='full_state',observation_spec=SPEC),torch.device('cpu'))
        n=FULL_STATE_FEATURE_SIZE
        checkpoint=dict(observation_mode='full_state',observation_spec=FULL_STATE_SPEC,
            model=VisualPolicy(n).state_dict(),feature_mean=[0.]*n,feature_std=[1.]*n,
            action_mean=[0.]*4,action_std=[1.]*4,vehicle={})
        actor=StudentActor(checkpoint,torch.device('cpu'))
        with self.assertRaisesRegex(ValueError,'requires the actual state'):
            actor.command(np.zeros((180,320,3),dtype=np.uint8),[0,0,1],np.zeros((21,11)))

    def test_privileged_features_have_separate_schema_and_physical_units(self):
        from Workflow.Learning.observations import full_state_features,observation_spec,FULL_STATE_FEATURE_SIZE
        v=dict(mass_kg=.87,gravity_m_s2=9.81,motor_thrust_coefficient=1.91e-6)
        hover=np.sqrt(.87*9.81/(4*1.91e-6));base=np.zeros(FEATURE_SIZE)
        values=full_state_features(base,[1,2,3],[0,0,0,1],[.1,.2,.3],np.full(4,hover),.87*9.81,v)
        self.assertEqual(len(values),FULL_STATE_FEATURE_SIZE)
        np.testing.assert_array_equal(values[:FEATURE_SIZE],base)
        np.testing.assert_allclose(values[FEATURE_SIZE:FEATURE_SIZE+3],[1,2,3])
        np.testing.assert_array_equal(values[FEATURE_SIZE+3:FEATURE_SIZE+12],np.eye(3).ravel())
        np.testing.assert_allclose(values[-5:],1)
        neg=full_state_features(base,[1,2,3],[0,0,0,-1],[.1,.2,.3],np.full(4,hover),.87*9.81,v)
        np.testing.assert_array_equal(values,neg)
        self.assertNotEqual(observation_spec('visual'),observation_spec('full_state'))
        self.assertEqual(observation_spec('visual')['feature_size'],57)
        for q in ([0,0,0,0],[np.nan,0,0,1]):
            with self.assertRaises(ValueError):full_state_features(base,[1,2,3],q,[0,0,0],np.full(4,hover),8.,v)

    def test_recovery_sampling_assigns_equal_probability_to_groups(self):
        from Workflow.Learning.train import recovery_weights,recovery_mask
        from types import SimpleNamespace
        mask=np.array([True,False,False,False])
        weights=recovery_weights(mask)
        self.assertAlmostEqual(weights[mask].sum(),.5)
        self.assertAlmostEqual(weights[~mask].sum(),.5)
        with self.assertRaises(ValueError):recovery_weights(np.zeros(4,dtype=bool))
        actions=np.zeros((3,4));features=np.zeros((3,FEATURE_SIZE))
        actions[0,1]=.04;features[1,HISTORY*3]=.03
        actual=recovery_mask(SimpleNamespace(actions=actions,features=features),4.)
        np.testing.assert_array_equal(actual,[True,True,False])

    def test_development_training_does_not_load_or_evaluate_test_examples(self):
        from Workflow.Learning.train import evaluate_test_split
        with patch('Workflow.Learning.train.EpisodeDataset') as dataset:
            with patch('Workflow.Learning.train.DataLoader') as loader:
                validate=unittest.mock.Mock()
                self.assertEqual(evaluate_test_split(None,None,96,validate,True),(None,None,None))
                dataset.assert_not_called();loader.assert_not_called();validate.assert_not_called()

    def test_recovery_gate_keeps_initial_transient_but_rejects_persistent_error(self):
        from Workflow.Learning.recovery_check import acceptance_error
        config={'validation':dict(max_position_error_m=.25,recovery_after_s=5.,max_recovered_position_error_m=.05)}
        self.assertIsNone(acceptance_error(config,0.,.15))
        self.assertIsNone(acceptance_error(config,6.,.03))
        self.assertIsNotNone(acceptance_error(config,6.,.06))
        self.assertIsNotNone(acceptance_error(config,0.,.26))
        self.assertIsNotNone(acceptance_error(config,0.,float('nan')))

    def test_interrupted_checkpoint_preserves_previous_model(self):
        from Workflow.Learning.train import save_checkpoint
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'best.pt'
            path.write_bytes(b'previous checkpoint')
            def interrupted_save(value,temporary):
                temporary.write_bytes(b'incomplete new checkpoint')
                raise OSError('simulated interrupted write')
            with patch('Workflow.Learning.train.torch.save',side_effect=interrupted_save):
                with self.assertRaises(OSError):save_checkpoint({},path)
            self.assertEqual(path.read_bytes(),b'previous checkpoint')
            self.assertFalse(path.with_suffix('.pt.tmp').exists())

    def test_frozen_config_and_disjoint_seeds(self):
        config=Path(__file__).with_name('analytical_nmpc_local.json')
        with tempfile.TemporaryDirectory() as folder:
            version=Path(folder)/'pilot'
            prepare(version,config,dict(train=[1],validation=[2],test=[3]))
            record,_=load_version(version)
            with self.assertRaises(FileExistsError):
                prepare(version,config,record['splits'])
            record['splits']['test']=[1]
            (version/'version.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'unique'):
                load_version(version)
            record['splits']['test']=[3]
            (version/'version.json').write_text(json.dumps(record))
            path=version/'config.json';path.chmod(0o644);path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'configuration changed'):
                load_version(version)

    def test_reject_incompatible_student_timing(self):
        config=json.loads(Path(__file__).with_name('analytical_nmpc_local.json').read_text())
        config['control_hz']=50
        with self.assertRaisesRegex(ValueError,'20 Hz'):
            validate_config(config)
        config['control_hz']=20;config['nmpc']['horizon_steps']=10
        with self.assertRaisesRegex(ValueError,'21-state'):
            validate_config(config)

    def test_features_use_only_position_history_and_reference(self):
        positions=np.array([[0,0,1],[.01,0,1],[.02,0,1]],dtype=np.float32)
        refs=np.zeros((21,11),dtype=np.float32);refs[:,:3]=[.3,.2,1.2]
        features=vector_features(positions,refs)
        self.assertEqual(features.shape,(FEATURE_SIZE,));self.assertEqual(FEATURE_SIZE,57)
        # Global translation changes absolute Vicon history but leaves relative reference features invariant.
        offset=np.array([1.,2.,3.]);shifted=refs.copy();shifted[:,:3]+=offset
        changed=vector_features(positions+offset,shifted)
        np.testing.assert_allclose(features[HISTORY*3:],changed[HISTORY*3:],atol=1e-6)
        for bad in [np.zeros((2,3)),np.full((3,3),np.nan)]:
            with self.assertRaises(ValueError):vector_features(bad,refs)

    def test_action_units_round_trip_and_physical_clipping(self):
        encoded=encode_action(8.8,[.1,-.2,.3],.87,9.81,4.)
        thrust,rates=decode_action(encoded,.87,9.81,4.,.87*9.81*2.5)
        self.assertAlmostEqual(thrust,8.8,places=6);np.testing.assert_allclose(rates,[.1,-.2,.3],atol=1e-7)
        thrust,rates=decode_action([-100,100,-100,0],.87,9.81,4.,.87*9.81*2.5)
        self.assertEqual(thrust,0);np.testing.assert_array_equal(rates,[4,-4,0])
        with self.assertRaises(ValueError):decode_action([np.nan,0,0,0],.87,9.81,4.,22.)


if __name__=='__main__':unittest.main()
