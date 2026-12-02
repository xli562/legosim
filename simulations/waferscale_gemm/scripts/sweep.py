import os
import sys
import subprocess
import re
import shutil
import tempfile
from tqdm import tqdm
from tqdm.std import tqdm as PbarType
from datetime import datetime as dt
from tqdm.contrib.logging import logging_redirect_tqdm
from itertools import product
from copy import deepcopy
from pathlib import Path
from typing import Iterator
import yaml
from dotenv import load_dotenv
load_dotenv()
PROJECT_ROOT = Path(os.getenv('PROJECT_ROOT'))
DOCKER_PROJECT_ROOT = Path(os.getenv('DOCKER_PROJECT_ROOT'))
PYUTILS_RDIR = Path(os.getenv('PYUTILS_RDIR'))
sys.path.insert(0, str(PROJECT_ROOT / PYUTILS_RDIR))
from xlogging import logger
from update_hyperparameters import (HyperparameterUpdater,
                                    CONFIG_DNAME, RUN_SCRIPT_FNAME,
                                    DesignParameterError)

SIMULATION_RDIR = Path('simulations/waferscale_gemm')
SIMULATION_ROOT = PROJECT_ROOT / SIMULATION_RDIR
TEMPLATES_DIR = SIMULATION_ROOT / 'scripts/resource'
DEFAULT_HPS_FNAME = 'default-hyperparams.yml'
SWEEP_HPS_FNAME = 'sweep-hyperparams.yml'
HPS_FNAME = 'design-parameters.yml'
RUNS_DIR = SIMULATION_ROOT / 'runs'

def gen_sweep_hps(sweep_params) -> Iterator[dict]:
    """ Generator of hyperparameter sets for the sweep
    
    Note
    --------
    Written with LLM, not checked
    """
    if not sweep_params:
        yield {}
        return
    def flatten(d, path=()):
        for key, value in d.items():
            if isinstance(value, dict):
                yield from flatten(value, path + (key,))
            else:
                yield path + (key,), value
    params = list(flatten(sweep_params))
    for combination in product(*(values for _, values in params)):
        result = {}
        for (path, _), value in zip(params, combination):
            d = result
            for key in path[:-1]:
                d = d.setdefault(key, {})
            d[path[-1]] = value.copy()
        yield result

def merge_hps(default:dict, override:dict) -> dict:
    """ Merges the default and sweep hypreparameter sets
    
    Note
    --------
    Written with LLM, not checked
    """
    if not override:
        return default
    result = deepcopy(default)
    for key, value in override.items():
        if (
            isinstance(value, dict)
            and isinstance(result.get(key), dict)
            and "value" not in value
        ):
            result[key] = merge_hps(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result

def init_run_dir(default_hps_txt:str, sweep_params_txt:str) -> Path:
    """ Initializes the run directory for one simulation """
    timestamp = dt.now().strftime("%y-%m-%d_%H-%M-%S")
    RUNS_DIR.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f'{timestamp}.', dir=RUNS_DIR))
    # Store the sweep setup
    with open(run_dir / DEFAULT_HPS_FNAME, 'w', encoding='utf-8') as f:
        f.write(default_hps_txt)
    with open(run_dir / SWEEP_HPS_FNAME, 'w', encoding='utf-8') as f:
        f.write(sweep_params_txt)
    return run_dir

def run_sim(run_dir: Path, sweep_hps:dict, pbar:PbarType) -> None:
    """ Run a single simulation. """

    pbar.set_description_str('Updating hyperparameters')
    hps = merge_hps(default_hps, sweep_hps)
    with open(run_dir / HPS_FNAME, 'w', encoding='utf-8') as f:
        yaml.safe_dump(hps, f, indent=2)
    hu = HyperparameterUpdater(hps, TEMPLATES_DIR, run_dir)
    try:
        hu.update()
    except DesignParameterError as e:
        logger.warning('Error encountered for '
                        f'sweep parameter set {sweep_hps!r}:\n'
                        f'{e}\n'
                        'Skipping...')
        shutil.rmtree(run_dir, ignore_errors=True)
        return
    pbar.set_description_str('Setting up environment')
    
    stdout_lines = []
    round_x_phase_x = re.compile(r'\*+\s*(Round \d+ Phase \d+)\s*\*+')
    with subprocess.Popen(['bash',
                           str(run_dir / CONFIG_DNAME / RUN_SCRIPT_FNAME)],
                          stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,
                          text=True) as p:
        # This for loop prints simulation status and
        # reads the output dir's path
        for line in p.stdout:
            line:str
            stdout_lines.append(line)
            round_match = round_x_phase_x.search(line)
            if ('setup_environment succeeded' in line
                or 'make: Entering directory' in line):
                pbar.set_description_str('Building simulation')
            elif '==== LegoSim Chiplet Simulator ====' in line:
                pbar.set_description_str('Initializing LEGOSim')
            elif round_match:
                pbar.set_description_str(round_match.group(1))
            elif 'End of Simulation' in line:
                pbar.set_description_str('Ending Simulation')
        retcode = p.wait()

    if retcode != 0:
        logger.warning(
            f'Simulation to {run_dir} failed '
            f'for sweep parameter set {sweep_hps!r}. '
        )
    else:
        pbar.set_description_str('Simulation completed')

if __name__ == '__main__':
    with open(SIMULATION_ROOT / DEFAULT_HPS_FNAME, 'r', encoding='utf-8') as f:
        default_hps_txt = f.read()
    with open(SIMULATION_ROOT / SWEEP_HPS_FNAME, 'r', encoding='utf-8') as f:
        sweep_params_txt = f.read()
    default_hps:dict = yaml.safe_load(default_hps_txt)
    sweep_params:dict = yaml.safe_load(sweep_params_txt)
    sweep_params = {} if sweep_params is None else sweep_params
    # Progress bar
    start = dt.now()
    logger.info(f'Sweep started')
    total_runs = sum(1 for _ in gen_sweep_hps(sweep_params))
    with logging_redirect_tqdm(), tqdm(
            gen_sweep_hps(sweep_params), total=total_runs,
            unit='run', dynamic_ncols=True,
            bar_format='{n_fmt}/{total_fmt} |{bar}| {desc}'
        ) as pbar:
            for sweep_hps in pbar:
                run_dir = init_run_dir(default_hps_txt, sweep_params_txt)
                run_sim(run_dir, sweep_hps, pbar)
    stop = dt.now()
    elapsed = stop - start
    d = elapsed.days
    h, remainder = divmod(elapsed.seconds, 3600)
    m, s = divmod(remainder, 60)
    logger.info(f'Sweep ended. Elapsed time: {d}d {h}h {m}m {s}s')
