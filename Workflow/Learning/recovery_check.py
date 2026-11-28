#!/usr/bin/env python3
"""CPU-only expert recovery gate; no rendering and no student test evaluation."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from Workflow.Learning.integrity import validate_config
from Workflow.Simulation.figs.simulator import Simulator


def acceptance_error(config, time_s, error_m):
    validation = config['validation']
    if not np.isfinite(error_m) or error_m > validation['max_position_error_m']:
        return 'Expert exceeded full-flight tracking limit'
    if (time_s >= validation.get('recovery_after_s', float('inf'))
            and error_m > validation.get('max_recovered_position_error_m', float('inf'))):
        return 'Expert exceeded recovered tracking limit'
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.config.read_text());validate_config(config)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    reports = []
    for seed in args.seeds:
        cfg = copy.deepcopy(config);cfg['seed'] = seed
        sim = Simulator(cfg);sim.paused = False
        initial_error = float(np.linalg.norm(sim.state.position-sim.reference()[0]))
        status = 'passed';reason = None
        try:
            for _ in range(int(np.ceil((sim.route.duration+2)/sim.control_dt))):
                sim.advance()
                reason = acceptance_error(cfg, sim.time, sim.telemetry[-1]['error_m'])
                if reason:
                    raise RuntimeError(reason)
        except (ValueError, RuntimeError) as error:
            status = 'failed';reason = str(error)
        rows = sim.telemetry
        tail = [r['error_m'] for r in rows if r['time_s'] >= cfg['validation']['recovery_after_s']]
        report = dict(seed=seed, status=status, reason=reason,
                      initial_error_m=initial_error, decisions=len(rows),
                      max_error_m=max([initial_error]+[r['error_m'] for r in rows]),
                      max_error_after_recovery_m=max(tail) if tail else None,
                      mean_solve_ms=float(np.mean([r['mpc_solve_ms'] for r in rows])) if rows else None)
        reports.append(report)
        (args.output/f'seed_{seed}.json').write_text(json.dumps(dict(summary=report,parameters=sim.episode_parameters,telemetry=rows),indent=2)+'\n')
        print(json.dumps(report), flush=True)
    result = dict(status='passed' if all(r['status']=='passed' for r in reports) else 'failed',episodes=reports)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
