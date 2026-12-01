"""Metric conventions used in the saved-run scientific figures."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from Workflow.Learning.audit_training_results import state_errors,rms_norm


class MetricTests(unittest.TestCase):
    def test_rms_does_not_cancel_opposite_signed_errors(self):
        errors=np.array([[.1,0,0],[-.1,0,0]])
        self.assertAlmostEqual(rms_norm(errors),.1)
        self.assertEqual(float(np.linalg.norm(errors.mean(0))),0.)

    def test_state_error_sign_units_and_wrapped_yaw(self):
        ref=[1.,2.,3.,.1,.2,.3,0,0,0,np.deg2rad(179),0]
        rows=[dict(time_s=0.,position_m=[1.1,1.8,3.],velocity_m_s=[.1,.2,.3],
            quaternion_xyzw=Rotation.from_euler('z',-179,degrees=True).as_quat().tolist(),reference=ref)]
        time,position,velocity,yaw=state_errors(rows)
        np.testing.assert_allclose(position,[[.1,-.2,0]],atol=1e-12)
        np.testing.assert_allclose(velocity,0,atol=1e-12)
        np.testing.assert_allclose(yaw,[2.],atol=1e-12)


if __name__=='__main__':unittest.main()
