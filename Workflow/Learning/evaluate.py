#!/usr/bin/env python3
"""Student-only closed-loop analytical rollout on held-out episode seeds.

There is no expert call, fallback command or pose teleportation during rollout.
The same full motor plant advances at 200 Hz; RGB is rendered at achieved pose.
"""
import argparse,collections,copy,hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from Workflow.Learning.policy import VisualPolicy
from Workflow.Learning.integrity import load_version
from Workflow.Learning.observations import HISTORY,IMAGE_WH,vector_features,decode_action,observation_spec,full_state_features
from Workflow.Simulation.figs.motor_model import MotorQuadrotor
from Workflow.Simulation.figs.dynamics import State
from Workflow.Simulation.randomization import sample_episode
from Workflow.Simulation.tasks.trajectory import make_trajectory


class StudentActor:
    def __init__(self,checkpoint,device):
        self.observation_mode=checkpoint.get('observation_mode','visual')
        spec=observation_spec(self.observation_mode)
        if checkpoint['observation_spec']!=spec:raise ValueError('Student observation schema mismatch')
        self.device=device;self.model=VisualPolicy(spec['feature_size']).to(device);self.model.load_state_dict(checkpoint['model']);self.model.eval()
        self.fm=torch.tensor(checkpoint['feature_mean'],device=device);self.fs=torch.tensor(checkpoint['feature_std'],device=device)
        self.am=torch.tensor(checkpoint['action_mean'],device=device);self.astd=torch.tensor(checkpoint['action_std'],device=device)
        self.vehicle=checkpoint['vehicle'];self.images=collections.deque(maxlen=HISTORY);self.positions=collections.deque(maxlen=HISTORY)

    def command(self,rgb,position,references,*,state=None):
        resized=np.asarray(Image.fromarray(rgb).resize(IMAGE_WH,Image.Resampling.BILINEAR)).copy()
        self.images.append(resized);self.positions.append(np.asarray(position).copy())
        frames=[self.images[0]]*(HISTORY-len(self.images))+list(self.images)
        positions=[self.positions[0]]*(HISTORY-len(self.positions))+list(self.positions)
        images=np.array(frames).transpose(0,3,1,2).reshape(1,HISTORY*3,IMAGE_WH[1],IMAGE_WH[0]).copy()
        features=vector_features(positions,references)
        if self.observation_mode=='full_state':
            if state is None:raise ValueError('Diagnostic full-state policy requires the actual state')
            if not np.allclose(state.position,position,rtol=0,atol=1e-12):raise ValueError('Position/state mismatch')
            features=full_state_features(features,state.velocity,state.orientation.as_quat(),state.body_rates,
                state.motor_speeds_rad_s,state.actuator_thrust_n,self.vehicle)
        with torch.no_grad():
            pred=self.model(torch.tensor(images,device=self.device).float()/127.5-1,(torch.tensor(features,device=self.device)[None]-self.fm)/self.fs)
            action=(pred[0]*self.astd+self.am).cpu().numpy()
        v=self.vehicle
        return (*decode_action(action,v['mass_kg'],v['gravity_m_s2'],v['max_body_rate_rad_s'],v['max_thrust_n']),action.tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--version',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=['test','validation'],default='test');args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');checkpoint=torch.load(args.checkpoint,map_location=device,weights_only=False)
    version,config=load_version(args.version)
    if checkpoint['dataset_index']['config_sha256']!=version['config_sha256']:raise ValueError('Checkpoint/dataset configuration mismatch')
    from Workflow.Simulation.rendering.threedgut import GaussianRenderer
    renderer=GaussianRenderer(config['rendering'],ROOT)
    first=checkpoint['dataset_index']['splits']['train'][0]
    source_metadata=json.loads((args.version/first['folder']/'dataset_metadata.json').read_text())['renderer']
    for key in ['checkpoint_sha256','alignment_sha256','camera_to_body','intrinsics']:
        if source_metadata[key]!=renderer.metadata[key]:raise ValueError('Training/evaluation renderer mismatch: '+key)
    reports=[];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    for seed in version['splits'][args.split]:
        folder=args.output/f'seed_{seed}';folder.mkdir();cfg=copy.deepcopy(config);cfg['seed']=seed
        task,actual,initial=sample_episode(cfg,np.random.default_rng(seed));route=make_trajectory(task)
        state=State(route.trajectory_function(0)[:3]+initial['initial_position_offset_m'],np.array(initial['initial_velocity_m_s']),
            Rotation.from_euler('xyz',np.deg2rad([initial['initial_roll_offset_deg'],initial['initial_pitch_offset_deg'],np.rad2deg(route.yaw_reference(0)[0])+initial['initial_yaw_offset_deg']])),np.zeros(3))
        plant=MotorQuadrotor(actual,config['vehicle'],config['geometric_controller']);state=plant.initialize_motor_state(state)
        teacher_folder=args.version/'episodes'/args.split/f'seed_{seed}'
        first_teacher=json.loads((teacher_folder/'rgb_actions.jsonl').read_text().splitlines()[0])
        np.testing.assert_allclose(state.position,first_teacher['position_m'],atol=1e-12)
        np.testing.assert_allclose(state.orientation.as_quat(),first_teacher['quaternion_xyzw'],atol=1e-12)
        np.testing.assert_allclose(state.velocity,first_teacher['velocity_m_s'],atol=1e-12)
        np.testing.assert_allclose(state.body_rates,first_teacher['observed_body_rates_rad_s'],atol=1e-12)
        np.testing.assert_allclose(state.motor_speeds_rad_s,first_teacher['observed_motor_speeds_rad_s'],atol=1e-12)
        np.testing.assert_allclose(state.actuator_thrust_n,first_teacher['observed_aerodynamic_thrust_n'],atol=1e-12)
        actor=StudentActor(checkpoint,device);dt=1/config['control_hz'];h=1/config['physics_hz'];count=int(np.ceil((route.duration+2)/dt))
        process=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x240','-r','20','-i','-','-an','-c:v','libx264','-threads','2','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'student_rollout.mp4')],stdin=subprocess.PIPE)
        rows=[];status='completed';reason=None;before=time.perf_counter()
        try:
            for step in range(count):
                t=step*dt;refs=np.array([np.r_[route.trajectory_function(t+j*dt),route.yaw_reference(t+j*dt)[1]] for j in range(21)])
                error=float(np.linalg.norm(state.position-refs[0,:3]))
                if error>.30 or np.linalg.norm(state.velocity)>1.5:
                    status='failed';reason='tracking/speed development guard exceeded';break
                rgb,_=renderer.render(state);start=time.perf_counter()
                privileged=dict(state=state) if actor.observation_mode=='full_state' else {}
                thrust,rates,raw=actor.command(rgb,state.position,refs,**privileged);infer_ms=(time.perf_counter()-start)*1000
                row=dict(time_s=t,position_m=state.position.tolist(),velocity_m_s=state.velocity.tolist(),quaternion_xyzw=state.orientation.as_quat().tolist(),
                    reference=refs[0].tolist(),error_m=error,action_thrust_n=thrust,action_body_rates_rad_s=rates.tolist(),raw_normalized_action=raw,policy_ms=infer_ms)
                rows.append(row)
                canvas=Image.new('RGB',(640,240),'white');canvas.paste(Image.fromarray(rgb),(0,35));draw=ImageDraw.Draw(canvas)
                draw.text((10,8),f'Student only · held-out seed {seed}',font=font,fill='#19334c')
                angles=state.orientation.as_euler('xyz',degrees=True)
                text=f't = {t:.2f} s\nError = {100*error:.1f} cm\nThrust = {thrust:.2f} N\nRoll/pitch/yaw:\n{angles[0]:+.1f}, {angles[1]:+.1f}, {angles[2]:+.1f} deg\nNo expert fallback'
                draw.multiline_text((330,45),text,font=font,fill='#19334c',spacing=5);process.stdin.write(canvas.tobytes())
                Image.fromarray(rgb).save(folder/'last_frame.jpg',quality=95)
                for _ in range(round(dt/h)):state=plant.step(state,thrust,rates,h)
                if step%100==0:print(f'Student seed={seed} t={t:.1f}/{count*dt:.1f}s error={error:.3f}m',flush=True)
        except (ValueError,RuntimeError) as error:
            status='failed';reason=str(error)
        finally:
            process.stdin.close()
            if process.wait()!=0:raise RuntimeError('Student video encoding failed')
        terminal_error=float(np.linalg.norm(state.position-route.trajectory_function(len(rows)*dt)[:3]))
        if status=='completed' and (not np.isfinite(terminal_error) or terminal_error>.30 or not np.isfinite(state.velocity).all() or np.linalg.norm(state.velocity)>1.5):
            status='failed';reason='Terminal state exceeds tracking/speed development guard'
        (folder/'trajectory.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        errors=np.array([r['error_m'] for r in rows]);teacher=json.loads((teacher_folder/'summary.json').read_text())
        report=dict(seed=seed,status=status,failure_reason=reason,decisions=len(rows),expected_decisions=count,simulated_seconds=len(rows)*dt,
            position_rms_m=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,position_max_m=float(errors.max()) if len(errors) else None,
            terminal_error_m=terminal_error,terminal_position_m=state.position.tolist(),full_teacher_rms_m=teacher['position_rms_m'],full_teacher_max_m=teacher['position_max_m'],
            mean_policy_ms=float(np.mean([r['policy_ms'] for r in rows])) if rows else None,teacher_calls_during_rollout=0,physics_backend=plant.physics_backend,
            nominal_mass_kg=config['vehicle']['mass_kg'],actual_mass_kg=actual['mass_kg'],wall_seconds=time.perf_counter()-before,
            note='RMS for failed rollouts covers survived prefix only; do not compare it as a completed-flight result.')
        (folder/'summary.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report);print(json.dumps(report),flush=True)
    summary=dict(status='closed_loop_evaluated',actor='student_only',observation_mode=checkpoint.get('observation_mode','visual'),diagnostic_privileged_state=checkpoint.get('observation_mode','visual')=='full_state',split=args.split,episodes=reports,completed=sum(r['status']=='completed' for r in reports),total=len(reports),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),renderer=renderer.metadata,
        note='Analytical development evaluation only; no Isaac or real hardware claim. Failed rollouts are retained and never silently replaced by expert commands.')
    (args.output/'evaluation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()
