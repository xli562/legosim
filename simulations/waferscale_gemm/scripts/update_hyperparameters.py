import os
import sys
import shutil
import copy
from pathlib import Path
import yaml
from pint import UnitRegistry
from dotenv import load_dotenv
load_dotenv()
PROJECT_ROOT = Path(os.getenv('PROJECT_ROOT'))
DOCKER_PROJECT_ROOT = Path(os.getenv('DOCKER_PROJECT_ROOT'))
PYUTILS_RDIR = Path(os.getenv('PYUTILS_RDIR'))
sys.path.insert(0, str(PROJECT_ROOT / PYUTILS_RDIR))
from xlogging import logger

from models import ASIC
from math_utils import factor_pairs
from file_utils import replace_cpp_vars, Mesh2DGraph, RunScriptBuilder

SIMULATION_RDIR = Path('simulations/waferscale_gemm')
SIMULATION_ROOT = PROJECT_ROOT / SIMULATION_RDIR
DOCKER_SIMULATION_ROOT = DOCKER_PROJECT_ROOT / SIMULATION_RDIR
CONFIG_DNAME = 'cfg'
BINARY_DNAME = 'bin'
SRC_DNAME = 'src'
SIM_CONFIG_FNAME = 'sim_config.yml'
TOPLGY_GRAPH_FNAME = 'topology.gv'
RUN_SCRIPT_FNAME = 'run.sh'
COMMS_PROTOCOL_H_FNAME = 'comms_protocol.h'

PINT_UNITS_PATH = PROJECT_ROOT / 'dependencies/pyutils/resource/pint_units.txt'
ureg = UnitRegistry(PINT_UNITS_PATH)

def _chiplet_layout(mesh_x_dim, mesh_y_dim, cpu_pos) -> tuple[str,str]:
    """ Returns chiplet layout based on mesh dimension and cpu position

    :return asic_layout: 
    :return cpu_layout:
    
    Note
    --------
    Written with LLM, not checked
    """
    cpu_pos = tuple(cpu_pos)
    rows = []
    for x in range(mesh_x_dim):
        coords = [
            f"{{{x},{y}}}"
            for y in range(mesh_y_dim)
            if (x, y) != cpu_pos
        ]
        if coords:
            rows.append("    " + ", ".join(coords))
    asic_layout = "{\n" + ",\n".join(rows) + "\n}"
    cpu_layout = f"{{\n    {{{cpu_pos[0]},{cpu_pos[1]}}}\n}}"
    return asic_layout, cpu_layout

class DesignParameterError(ValueError):
    pass

class HyperparameterUpdater:
    SIM_CONFIG_TEMPLATE_FNAME = 'sim_config_template.yml'
    RUN_SCRIPT_TEMPLATE_FNAME = 'run_template.sh'

    def __init__(self, hyperparams:Path|dict,
                 templates_dir:Path, run_dir:Path):
        """ Initializes the design parameter updater

        :param hyperparams: Path to the hyperparameters file, or a dictionary
                containing design parameters
        :param templates_dir: Template configuration files are stored here
        :param run_dir: Contains input and output files
                specific to this simulation run
        """
        # Input processing
        required_templates = {self.SIM_CONFIG_TEMPLATE_FNAME,
                              self.RUN_SCRIPT_TEMPLATE_FNAME}
        templates = {f.name for f in templates_dir.iterdir() if f.is_file()}
        missing_templates = required_templates - templates
        if missing_templates:
            raise FileNotFoundError('Required templates not found '
                                    f'in {templates_dir}: '
                                    f'{', '.join(sorted(missing_templates))}')

        if isinstance(hyperparams, Path):
            with open(hyperparams, 'r', encoding='utf-8') as f:
                self.hp:dict = yaml.safe_load(f)
        elif isinstance(hyperparams, dict):
            self.hp = hyperparams
        else:
            raise ValueError('hyperparams must be either a dictionary'
                             'or a path to a YAML file. '
                             f'Got {hyperparams}')
        self.WORKLOAD_TYPE = self.hp['workload']['target']['value']
        self.RUN_DIR = run_dir
        self.DOCKER_RUN_DIR = DOCKER_PROJECT_ROOT / run_dir.relative_to(PROJECT_ROOT)
        self._init_asic()
        self._init_run_dir()
        self._init_sim_config(templates_dir)
        # Match Popnet's one-cycle pipeline stage; omitted graph values are zero.
        self.graph = Mesh2DGraph(node_attr={'pipeline_stage_delay': '1'})
        self._init_run_script_builder(templates_dir)
        self.comms_prtc_replacements = []

    @property
    def _asic_cnt(self) -> int:
        mesh_dim = self.hp['topology']['mesh-dimension']['value']
        return mesh_dim[0] * mesh_dim[1] - 1

    @property
    def _mesh_xy_dim(self) -> tuple:
        return self.hp['topology']['mesh-dimension']['value']

    @property
    def _mkn(self) -> list:
        r""" List of M, K, and N.

        Note
        -------- 
        Matrix sizes: A (M\*K), B (K\*N), C(M\*N)
        """
        return self.hp['workload']['gemm-matrices-dimensions']['value']

    def _init_run_dir(self):
        """ Create a snapshot of the simulation into the run directory """
        for dirname in ('src',):
            shutil.copytree(SIMULATION_ROOT / dirname,
                            self.RUN_DIR / dirname)

    def _init_sim_config(self, templates_dir:Path):
        """ Initializes `self.sim_config` from the sim_config template """
        sim_config_path = templates_dir / self.SIM_CONFIG_TEMPLATE_FNAME
        with open(sim_config_path, 'r', encoding='utf-8') as f:
            self.sim_config:dict = yaml.safe_load(f)
        # Specify CPU binary path
        cpu_binary_path = self.DOCKER_RUN_DIR / BINARY_DNAME / f'{self.WORKLOAD_TYPE}_cpu'
        self.sim_config['phase1'][0]['args'].append(str(cpu_binary_path))
        # Specify ASIC binary path
        asic_template = self.sim_config['phase1'].pop()
        for asic_id in range(self._asic_cnt):
            asic_config = copy.deepcopy(asic_template)
            asic_config['cmd'] = str(self.DOCKER_RUN_DIR
                                     / BINARY_DNAME
                                     / f'{self.WORKLOAD_TYPE}_asic')
            asic_config['args'] = [str(asic_id), self.asic.latency]
            asic_config['log'] = f'asic_{asic_id}.log'
            self.sim_config['phase1'].append(asic_config)
        # Specify topology file path
        toplgy_file_path = self.DOCKER_RUN_DIR / CONFIG_DNAME / TOPLGY_GRAPH_FNAME
        popnet_args = ['-G', str(toplgy_file_path)]
        self.sim_config['phase2'][0]['args'].extend(popnet_args)

    def _init_asic(self):
        """ Initializes the ASICs' analytical model """
        self.asic = ASIC(*self._mkn)

    def _init_run_script_builder(self, templates_dir:Path):
        """ Initializes `self.run_script_builder` """
        template_script_path = templates_dir / self.RUN_SCRIPT_TEMPLATE_FNAME
        self.run_script_builder = RunScriptBuilder(template_script_path)
        self.run_script_builder.fill('SIMULATION_ROOT', DOCKER_SIMULATION_ROOT)
        self.run_script_builder.fill('SIM_CONFIG_YAML_PATH',
                self.DOCKER_RUN_DIR / CONFIG_DNAME / SIM_CONFIG_FNAME)
        self.run_script_builder.fill('RUN_DIR', self.DOCKER_RUN_DIR)

    def _clock(self):
        """ Update the clock hyperparameters
         
        Note
        --------
        `clock_rate` in the sim_config is (simlet_clk_freq)/(e-NoC_clk_freq)
        """
        # The e-NoC clock is used as reference frequency for all other clocks.
        enoc_clk_config = self.hp['clock']['electrical-network']
        enoc_freq = ureg.Quantity(enoc_clk_config['value'],
                                  enoc_clk_config['unit'])

        # CPU clock
        cpu_clk_config = self.hp['clock']['cpu']
        cpu_freq = ureg.Quantity(cpu_clk_config['value'],
                                 cpu_clk_config['unit'])
        # Update clock rate
        cpu_clk_rate = (cpu_freq / enoc_freq).m_as('rate')
        self.sim_config['phase1'][0]['clock_rate'] = cpu_clk_rate
        # Update SniperSim arguments
        cpu_ghz = str(cpu_freq.m_as('GHz'))
        cpu_freq_args = ['-g', f'perf_model/core/frequency={cpu_ghz}']
        self.sim_config['phase1'][0]['args'][:0] = cpu_freq_args

        # ASIC clock
        asic_clk_config = self.hp['clock']['asic']
        asic_freq = ureg.Quantity(asic_clk_config['value'],
                                  asic_clk_config['unit'])
        asic_clk_rate = (asic_freq / enoc_freq).m_as('rate')
        for asic_id in range(self._asic_cnt):
            self.sim_config['phase1'][asic_id+1]['clock_rate'] = asic_clk_rate

    def _topology(self):
        # Input check
        mesh_x_dim, mesh_y_dim = self._mesh_xy_dim
        cpu_pos = tuple(self.hp['topology']['cpu-position']['value'])
        if cpu_pos[0] > mesh_x_dim - 1 or cpu_pos[1] > mesh_y_dim - 1:
            raise DesignParameterError(
                f'The CPU at {cpu_pos} is outside the '
                f'{mesh_x_dim}x{mesh_y_dim} mesh'
            )
        if self.WORKLOAD_TYPE == 'gemm':
            M, K, N = self._mkn
            valid_tile_layouts = factor_pairs(self._asic_cnt)
            for valid_tile_layout in valid_tile_layouts:
                row_block_count, col_block_count = valid_tile_layout
                if (M % row_block_count == 0) and (N % col_block_count == 0):
                    break
            else:
                raise DesignParameterError(
                    f'Infeasible matrix dimensions M = {M}, K = {K}, N = {N}. '
                    '(M, N) needs to be divisible by at least one of '
                    f'{valid_tile_layouts}'
                )

        # Mesh dimension
        # Update dimension definitions in the C++ header file
        self.comms_prtc_replacements.append(['static constexpr int',
                                             'MESH_X_DIM', mesh_x_dim])
        self.comms_prtc_replacements.append(['static constexpr int',
                                             'MESH_Y_DIM', mesh_y_dim])
        # Update SniperSim core count and Popnet node count
        cpu_core_count_args = ['-n', str(self._asic_cnt)]
        self.sim_config['phase1'][0]['args'][:0] = cpu_core_count_args
        popnet_node_count_args = ['-A', str(mesh_x_dim * mesh_y_dim)]
        self.sim_config['phase2'][0]['args'][:0] = popnet_node_count_args
        # Update the graphviz topology description
        self.graph.build_mesh(mesh_x_dim, mesh_y_dim)
        # Update the run script
        self.run_script_builder.fill('MESH_WIDTH', mesh_x_dim)
        self.run_script_builder.fill('MESH_HEIGHT', mesh_y_dim)

        # CPU position
        # Update chiplet layout definitions in the C++ header file
        asic_layout, cpu_layout = _chiplet_layout(*self._mesh_xy_dim, cpu_pos)
        self.comms_prtc_replacements.append(['static constexpr Mesh2DCoord',
                                             'ASIC_SLOTS[]', asic_layout])
        self.comms_prtc_replacements.append(['static constexpr Mesh2DCoord',
                                             'CPU_SLOTS[]', cpu_layout])

        # Flit size
        flit_size = int(ureg.Quantity(
            self.hp['topology']['flit-size']['value'],
            self.hp['topology']['flit-size']['unit']).m_as('byte'))
        # Suggested by LLM: 'FLITS_PER_PACKAGE' = flit_size / 64
        if flit_size % 8 != 0:
            raise DesignParameterError(f'Cannot support flit size {flit_size}. '
                                       'Flit size must be multiples of 8 bytes')
        # Update the run script
        self.run_script_builder.fill('FLITS_PER_PACKAGE', flit_size // 8)
        # Update Popnet args in sim_config
        popnet_flit_args = ['-F', str(flit_size // 8)]
        self.sim_config['phase2'][0]['args'][:0] = popnet_flit_args
        # comms_protocol.h
        self.comms_prtc_replacements.append(['static constexpr int',
                                             'FLIT_SIZE', flit_size])

    def _workload(self):
        # What is the workload
        self.run_script_builder.fill('WORKLOAD_TYPE', self.WORKLOAD_TYPE)
        if self.WORKLOAD_TYPE == 'gemm':
            # Compatilibity with the specified topology is
            # checked in self._topology()
            M, K, N = self._mkn
            self.comms_prtc_replacements.append(['static constexpr int', 'M', M])
            self.comms_prtc_replacements.append(['static constexpr int', 'K', K])
            self.comms_prtc_replacements.append(['static constexpr int', 'N', N])
        elif self.WORKLOAD_TYPE == 'urt':
            payload_size = self.hp['workload']['urt-payload-size']
            payload_byte_cnt = int(ureg.Quantity(
                payload_size['value'],payload_size['unit']).m_as('byte'))
            msg_per_asic = int(self.hp['workload']['urt-message-count-per-asic']['value'])
            self.comms_prtc_replacements.append(['static constexpr int',
                                                 'URT_PAYLOAD_SIZE',
                                                 payload_byte_cnt])
            self.comms_prtc_replacements.append(['static constexpr int',
                                                 'URT_MSG_CNT',  msg_per_asic])
        else:
            raise DesignParameterError('Unrecognized workload type: '
                                       f'{self.WORKLOAD_TYPE}')

    def _router(self):
        # Number of virtual channels and their depths
        vc_count = self.hp['router']['virtual-channel-count']['value']
        vc_depth = self.hp['router']['virtual-channel-depth']['value']
        popnet_vc_args = ['-V', str(vc_count), '-B', str(vc_depth)]
        self.sim_config['phase2'][0]['args'][:0] = popnet_vc_args

    def update(self):
        self._clock()
        self._topology()
        self._workload()
        self._router()
        # Write the graphviz topology file
        self.graph.save(self.RUN_DIR / CONFIG_DNAME / TOPLGY_GRAPH_FNAME)
        # Write the simulation's run script
        self.run_script_builder.write_file(self.RUN_DIR / CONFIG_DNAME / RUN_SCRIPT_FNAME)
        # Write the comms protocol C++ header file
        replace_cpp_vars(self.RUN_DIR / SRC_DNAME / COMMS_PROTOCOL_H_FNAME,
                         self.comms_prtc_replacements)
        # Write the sim_config YAML file
        with open(self.RUN_DIR / CONFIG_DNAME / SIM_CONFIG_FNAME, 'w', encoding='utf-8') as f:
            yaml.safe_dump(self.sim_config, f, indent=2)
