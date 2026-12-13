"""
run_jax.py
==========
Runs JaxPlan (pyRDDLGym-jax) on an RDDL domain/instance and saves the episode.

It needs an environment with pyRDDLGym-jax (Python >= 3.12): main.py launches
it with the interpreter given by --jax-python / $JAXPLAN_PYTHON, so it is
independent of the environment used by discovery and encoding.

Usage:
    python src/run_jax.py --domain out/domain.rddl --instance out/instance.rddl \
        --config configs/jaxplan_fast.cfg --outdir out/jaxplan

Outputs (in --outdir, default: the folder of the domain):
    planner_output.txt   all console output
    policy.json          state, action, reward of every step
"""
import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description='Run JaxPlan on an RDDL domain/instance.')
parser.add_argument('--domain', required=True, help='path of domain.rddl')
parser.add_argument('--instance', required=True, help='path of instance.rddl')
parser.add_argument('--config', required=True, help='planner config file (.cfg)')
parser.add_argument('--outdir', default=None,
                    help='folder for planner_output.txt and policy.json '
                         '(default: folder of the domain)')
parser.add_argument('--cache-dir', default=None,
                    help='JAX persistent compilation cache (default: <outdir>/../jax_cache)')
parser.add_argument('--seed', type=int, default=None, help='seed of env.reset')
args = parser.parse_args()

out_dir = args.outdir or os.path.dirname(os.path.abspath(args.domain))
os.makedirs(out_dir, exist_ok=True)
LOG_FILE = os.path.join(out_dir, 'planner_output.txt')
POLICY_FILE = os.path.join(out_dir, 'policy.json')
cache_dir = args.cache_dir or os.path.join(os.path.dirname(os.path.abspath(out_dir)), 'jax_cache')

import jax  # noqa: E402
jax.config.update("jax_compilation_cache_dir", cache_dir)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 10)

import numpy as np  # noqa: E402
import pyRDDLGym  # noqa: E402
from pyRDDLGym_jax.core.config import load_config  # noqa: E402
from pyRDDLGym_jax.core.controller import JaxOnlineController  # noqa: E402
from pyRDDLGym_jax.core.planner import create_planner  # noqa: E402


class Tee:
    '''Writes everything both to the console and to a file.'''
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


def to_jsonable(x):
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, jax.Array)):
        return np.asarray(x).tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


log = open(LOG_FILE, "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, log)
sys.stderr = Tee(sys.__stderr__, log)

planner_args, _, train_args = load_config(args.config)

myEnv = pyRDDLGym.make(args.domain, args.instance, vectorized=True)

planner = create_planner(rddl=myEnv.model, **planner_args)
controller = JaxOnlineController(planner, **train_args)

trace = []
total_reward = 0
state, _ = myEnv.reset(seed=args.seed)
for step in range(myEnv.horizon):
    action = controller.sample_action(state)
    next_state, reward, done, info, _ = myEnv.step(action)
    total_reward += reward
    print(f'step = {step}  action = {action}  reward = {reward}')
    trace.append({
        "step": step,
        "state": to_jsonable(state),
        "action": to_jsonable(action),
        "reward": float(reward),
        "next_state": to_jsonable(next_state),
    })
    state = next_state
    if done:
        break
print(f'episode ended with reward {total_reward}')
myEnv.close()

with open(POLICY_FILE, "w", encoding="utf-8") as f:
    json.dump({"domain": args.domain, "instance": args.instance,
               "total_reward": float(total_reward), "steps": trace}, f, indent=2)
print(f'output saved to {LOG_FILE}, policy saved to {POLICY_FILE}')

sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
log.close()
