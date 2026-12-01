"""Campaign split isolation, safe resume and strict/partial dataset boundaries."""
import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Workflow.Learning.prepare import prepare,prepare_from_plan
from Workflow.Learning.collect import pending_episode_seeds
from Workflow.Learning.data import build_index
from Workflow.Learning.data import EpisodeDataset
from Workflow.Learning.status import collection_status
from Workflow.Learning.integrity import load_version

CONFIG=Path(__file__).with_name('configs')/'analytical_nmpc_recovery.json'


class CampaignTests(unittest.TestCase):
    def test_images_are_loaded_lazily_with_bounded_cache_and_checksum_guard(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            v=Path(tmp);(v/'config.json').write_text(CONFIG.read_text());folder=v/'episode';folder.mkdir()
            rows=[];refs=np.zeros((21,11));refs[:,2]=1.
            for i in range(3):
                image=folder/f'{i}.png';Image.new('RGB',(320,180),(20+i,30,40)).save(image)
                rows.append(dict(image=image.name,image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),position_m=[0.,0.,1.],reference_horizon=refs.tolist(),action_thrust_n=8.5,action_body_rates_rad_s=[0.,0.,0.]))
            path=folder/'rgb_actions.jsonl';path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            index=dict(splits=dict(train=[dict(folder='episode',seed=1,jsonl_sha256=hashlib.sha256(path.read_bytes()).hexdigest())]))
            with patch('Workflow.Learning.data.Image.open',wraps=Image.open) as opened:
                dataset=EpisodeDataset(v,index,'train',image_cache_size=2)
                opened.assert_not_called()
            pixels,_,_=dataset[0]
            self.assertEqual(tuple(pixels.shape),(9,90,160));self.assertEqual(len(dataset.image_cache),1)
            np.testing.assert_array_equal(pixels[:3],pixels[3:6])
            dataset[2];self.assertLessEqual(len(dataset.image_cache),2)
            dataset.image_cache.clear();(folder/'0.png').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError,'image changed'):dataset[0]

    def test_plan_freezes_disjoint_ranges_and_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=root/'plan.json'
            record=dict(schema_version=1,config=str(CONFIG.resolve()),seed_ranges=dict(train=dict(start=10,count=2),validation=dict(start=20,count=1),test=dict(start=30,count=1)))
            plan.write_text(json.dumps(record));version=root/'v1'
            prepared=prepare_from_plan(version,plan)
            self.assertEqual(prepared['splits']['train'],[10,11]);self.assertEqual(prepared['planned_episodes'],4)
            self.assertEqual((version/'campaign_plan.json').read_bytes(),plan.read_bytes())
            prepared['splits']['test']=[31]
            (version/'version.json').write_text(json.dumps(prepared))
            with self.assertRaisesRegex(ValueError,'frozen campaign plan'):load_version(version)
            record['seed_ranges']['test']['start']=11;plan.write_text(json.dumps(record))
            with self.assertRaises(ValueError):prepare_from_plan(root/'bad',plan)
            self.assertFalse((root/'bad').exists())

    def test_partial_review_never_creates_a_trainable_full_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            v=Path(tmp)/'v';prepare(v,CONFIG,dict(train=[1],validation=[2],test=[3]))
            partial=build_index(v,allow_incomplete=True)
            self.assertFalse(partial['collection_complete']);self.assertEqual(len(partial['missing_episodes']),3)
            self.assertFalse((v/'dataset_index.json').exists())
            with self.assertRaisesRegex(ValueError,'Missing/incomplete'):build_index(v)
            progress=collection_status(v)
            self.assertEqual(progress['splits']['train']['pending'],1)

    def test_resume_audits_successes_and_refuses_partial_or_corrupt_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            v=Path(tmp);cfg=json.loads(CONFIG.read_text());folder=v/'episodes/train/seed_1';folder.mkdir(parents=True)
            (folder/'summary.json').write_text(json.dumps(dict(status='passed',samples=10)))
            (folder/'config.json').write_text(json.dumps(dict(cfg,seed=1)))
            (folder/'episode_parameters.json').write_text(json.dumps(dict(seed=1,physics_backend='dev_quad_motor_rk4')))
            with self.assertRaises(FileExistsError):pending_episode_seeds(v,'train',[1,2],cfg)
            with patch('Workflow.Learning.collect.audit_episode',return_value=dict(samples=10)) as audit:
                self.assertEqual(pending_episode_seeds(v,'train',[1,2,3],cfg,resume=True,limit=1),[2])
                audit.assert_called_once_with(folder)
            with patch('Workflow.Learning.collect.audit_episode',side_effect=ValueError('checksum mismatch')):
                with self.assertRaisesRegex(ValueError,'checksum'):pending_episode_seeds(v,'train',[1],cfg,resume=True)
            (folder/'failure.json').write_text('{}')
            with self.assertRaisesRegex(FileExistsError,'retained'):pending_episode_seeds(v,'train',[1],cfg,resume=True)
            self.assertTrue((folder/'summary.json').exists())


if __name__=='__main__':unittest.main()
