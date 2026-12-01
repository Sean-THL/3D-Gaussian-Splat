"""Validate the frozen configuration and temporal contract before GPU work."""
import hashlib
import json
from pathlib import Path

import numpy as np

from Workflow.Learning.observations import SPEC


def validate_config(config):
    if (config['vehicle']['mass_kg'] != .87
            or config['vehicle']['rotation_model'] != 'upstream_motor'
            or config['controller']['type'] != 'nmpc'
            or config.get('dynamics_model') != 'quadrotor'):
        raise ValueError('Expected 0.87 kg analytical motor plant with NMPC expert')
    control = float(config['control_hz'])
    physics = float(config['physics_hz'])
    if not np.isfinite([control, physics]).all() or control <= 0 or physics <= 0:
        raise ValueError('Positive finite simulation frequencies required')
    if not np.isclose(1 / control, SPEC['history_dt_s'], rtol=0, atol=1e-12):
        raise ValueError('Student schema requires 20 Hz observations and references')
    if not np.isclose(physics / control, round(physics / control)) or physics < control:
        raise ValueError('Physics frequency must be an integer multiple of control frequency')
    if config['nmpc']['horizon_steps'] != 20:
        raise ValueError('Student schema requires a 21-state reference horizon')


def load_version(folder):
    folder = Path(folder)
    raw = (folder / 'config.json').read_bytes()
    record = json.loads((folder / 'version.json').read_text())
    if hashlib.sha256(raw).hexdigest() != record['config_sha256']:
        raise ValueError('Frozen dataset configuration changed')
    config = json.loads(raw)
    validate_config(config)
    splits = record['splits']
    if set(splits) != {'train', 'validation', 'test'} or any(not seeds for seeds in splits.values()):
        raise ValueError('Nonempty train, validation and test seed lists required')
    seeds = [seed for group in splits.values() for seed in group]
    if any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be nonnegative integers, unique within and across splits')
    if 'campaign_plan_sha256' in record:
        plan_raw=(folder/'campaign_plan.json').read_bytes()
        if hashlib.sha256(plan_raw).hexdigest()!=record['campaign_plan_sha256']:raise ValueError('Frozen campaign plan changed')
        plan=json.loads(plan_raw)
        expected={name:list(range(bounds['start'],bounds['start']+bounds['count'])) for name,bounds in plan['seed_ranges'].items()}
        if splits!=expected:raise ValueError('Episode splits differ from the frozen campaign plan')
    return record, config
