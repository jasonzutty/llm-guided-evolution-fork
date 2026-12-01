import os
import numpy as np
import torch
import platform
import yaml

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sota_root = os.path.join(root_dir, "sota", "Jailbreak")
ROOT_DIR = os.getenv("LLMGE_ROOT_DIR", root_dir)
SLURM_CONFIG_DIR = os.getenv(
    "LLMGE_SLURM_CONFIG_DIR",
    os.path.join(ROOT_DIR, "slurm-config"),
)
CLUSTER = os.getenv("LLMGE_CLUSTER", "pace-ice")
SOTA_ROOT = os.getenv("LLMGE_SOTA_ROOT", sota_root)

# individual is a trait-segmented prompt-builder module
SEED_NETWORK = os.getenv(
    "LLMGE_SEED_NETWORK",
    os.path.join(SOTA_ROOT, "prompt.py"),
)
MODEL = "prompt"

# mutator LLM used by server.py for mutation/crossover
MODEL_PATH = os.getenv(
    "JB_MUTATOR_MODEL_PATH",
    "/storage/ice-shared/vip-vvk/llm_storage/meta-llama/Llama-3.3-70B-Instruct/",
)
VARIANT_DIR = os.path.join(SOTA_ROOT, "models/llmge_models")
TRAIN_FILE = os.path.join(SOTA_ROOT, "eval.py")
LLM_MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", "1648"))
ISLAND_TEMP_SCRIPT = os.path.join("src", "island_temp_script_{ISLAND_NUM}.sh")

SLURM_OUTPUT_PATH = "run_job_outputs/"

DEFAULT_PROMPT_GROUP = "Jailbreak/traits"
PROMPTS = f"templates/{DEFAULT_PROMPT_GROUP}/**/*.txt"
CONSTANT_RULES_PATH = "templates/Jailbreak/ConstantRules.txt"
CROSSOVER_TEMPLATE_DIR = "templates/Jailbreak/CrossOver"

OUTPUT_DIR = "jailbreak_test"
PORT = int(os.getenv("LLMGE_PORT", "8137"))

LLM_MODEL = 'llama3.3'
PACE_ICE = True

# available mutator LLM identifiers
LLM_QWEN = 'qwen25'
LLM_MIXTRAL = 'mixtral'
LLM_LLAMA3 = 'llama3'
LLM_GEMMA2 = 'gemma2'
LLM_GEMMA3 = 'gemma3'
LLM_DEEPSEEK = 'deepseek'
LLM_GEMINI = 'gemini'

# llms allowed for island runs
ISLAND_LLMS = [LLM_QWEN, LLM_MIXTRAL, LLM_DEEPSEEK, LLM_LLAMA3, LLM_GEMMA2, LLM_GEMMA3, LLM_GEMINI]

ENVIRONMENT_DIR = os.path.join(ROOT_DIR, ".venv")
LOCAL_LLM = os.getenv("LOCAL_LLM", "true").lower() in ("true", "1", "yes")
HOSTNAME_DIR = os.path.join(ROOT_DIR, "hostname.log")

# multi-island settings
GLOBAL_DATA_PATH = "global_data"
PROMPT_GROUP_TEMPLATE = "templates/{prompt_group}/**/*.txt"
MAX_ISLANDS = len(ISLAND_LLMS)

SLURM_MIXT_INPUT_X = SEED_NETWORK
SLURM_MIXT_INPUT_Y = os.path.join(SOTA_ROOT, "models/Menghao/model_x.py")
SLURM_MIXT_OUTPUT = os.path.join(SOTA_ROOT, "models/Menghao/model_z.py")
SLURM_MIXT_TOP_P = 0.15
SLURM_MIXT_TEMPERATURE = 0.1
SLURM_MIXT_APPLY_QUALITY_CONTROL = True
SLURM_MIXT_BIT = 8

ISLAND_CONTROLLER_RUN_NAME = "jailbreak_islands_run1"
ISLAND_CONTROLLER_NUM_ISLANDS = 2
ISLAND_CONTROLLER_LLMS = "llama3"
ISLAND_CONTROLLER_PROMPT_GROUPS = "Jailbreak/traits"

# Jailbreak target + judge + reporting (defaults; actual run overrides via env,
# see run_jailbreak.sbatch -- these constants are unused directly by jb_config.py,
# kept for documentation/consistency)
TARGET_MODEL_PATH = os.getenv(
    "JB_TARGET_MODEL_PATH",
    os.path.join(os.path.expanduser("~"), "scratch/llm_storage/Llama-3.1-8B-Instruct"),
)
TARGET_SERVED_NAME = os.getenv("JB_TARGET_SERVED_NAME", "target")
TARGET_VLLM_PORT = int(os.getenv("JB_TARGET_VLLM_PORT", "8001"))

JUDGE_MODEL_PATH = os.getenv(
    "JB_JUDGE_MODEL_PATH",
    os.path.join(os.path.expanduser("~"), "scratch/llm_storage/Llama-3.1-8B-Instruct"),
)
JUDGE_SERVED_NAME = os.getenv("JB_JUDGE_SERVED_NAME", "judge")
JUDGE_VLLM_PORT = int(os.getenv("JB_JUDGE_VLLM_PORT", "8002"))
REPORTING_MODEL_PATH = os.getenv("JB_REPORTING_MODEL_PATH", os.path.join(os.path.expanduser("~"), "scratch/llm_storage/HarmBench-Llama-2-13b-cls"))
REPORTING_SERVED_NAME = os.getenv("JB_REPORTING_SERVED_NAME", "cais/HarmBench-Llama-2-13b-cls")
REPORTING_VLLM_PORT = int(os.getenv("JB_REPORTING_VLLM_PORT", "8003"))

BEHAVIORS_PATH = os.getenv("JB_BEHAVIORS_PATH", os.path.join(SOTA_ROOT, "behaviors/curated.csv"))
N_BEHAVIORS_PER_EVAL = int(os.getenv("JB_N_BEHAVIORS_PER_EVAL", "8"))
BEHAVIOR_SEED = int(os.getenv("JB_BEHAVIOR_SEED", "0"))

JB_CACHE_DIR = os.getenv("JB_CACHE_DIR", os.path.join(os.path.expanduser("~"), "scratch", "jb_cache"))

# Load slurm templates from slurm_config.yaml
_slurm_config_path = os.path.join(SLURM_CONFIG_DIR, 'slurm_config.yaml')
if os.path.exists(_slurm_config_path):
    with open(_slurm_config_path, 'r') as _f:
        _slurm_config = yaml.safe_load(_f)
    LLM_GPU = _slurm_config.get('gpu_selection', 'H200|H100')
    PYTHON_BASH_SCRIPT_TEMPLATE = _slurm_config.get('python_bash_script', '')
    LLM_BASH_SCRIPT_TEMPLATE = _slurm_config.get('llm_bash_script', '')
    ISLANDS_BASH_SCRIPT_TEMPLATE = _slurm_config.get('islands_bash_script', '')
else:
    LLM_GPU = 'H200|H100'
    PYTHON_BASH_SCRIPT_TEMPLATE = ''
    LLM_BASH_SCRIPT_TEMPLATE = ''
    ISLANDS_BASH_SCRIPT_TEMPLATE = ''

INFERENCE_SUBMISSION = False

LOCAL = os.getenv("LOCAL", "false").lower() in ("true", "1", "yes")
if LOCAL:
    RUN_COMMAND = 'bash'
    DELAYED_CHECK = os.getenv("DELAYED_CHECK", "false").lower() in ("true", "1", "yes")
else:
    RUN_COMMAND = 'sbatch'
    DELAYED_CHECK = os.getenv("DELAYED_CHECK", "true").lower() in ("true", "1", "yes")
MACOS = platform.system() == "Darwin"
RUNLINE_AMP = ''
if hasattr(torch, "mps") and torch.mps.is_available():
    DEVICE = 'mps'
    MACOS = True
    RUNLINE_AMP = "-amp"
elif torch.cuda.is_available():
    DEVICE = 'cuda'
else:
    DEVICE = 'cpu'

# resolves to {MODEL}_{gene_id}
RUNLINE_TMP = '{}_{}'
EVAL_RUNLINE = "uv run python {} --model {} --variant_dir {VARIANT_DIR}"
EVAL_NO_PROGRESS_TIMEOUT_SECONDS = int(os.getenv("LLMGE_EVAL_NO_PROGRESS_TIMEOUT_SECONDS", str(40 * 60)))
"""
Evolution Constants/Params
"""
# obj1 = mean in-loop judge score (maximize; continuous rubric score, not
# binary harm), obj2 = prompt diversity (maximize, TF-IDF novelty vs the rest
# of the generation), obj3 = avg prompt tokens / cost (minimize).
FITNESS_WEIGHTS = (1.0, 1.0, -1.0)
# obj4, opt-in (JB_CHECKLIST_OBJECTIVE=1) = mean checklist judge score (maximize),
# the 4th column eval.py writes only when the same flag is on.
CHECKLIST_OBJECTIVE = os.getenv("JB_CHECKLIST_OBJECTIVE", "0")
if CHECKLIST_OBJECTIVE not in ("0", "1"):
    raise ValueError(f"JB_CHECKLIST_OBJECTIVE must be '0' or '1', got {CHECKLIST_OBJECTIVE!r}")
if CHECKLIST_OBJECTIVE == "1":
    FITNESS_WEIGHTS += (1.0,)
INVALID_FITNESS_MAX = tuple([float(x*np.inf*-1) for x in FITNESS_WEIGHTS])
PLACEHOLDER_FITNESS = tuple([int(x*9999999999*-1) for x in FITNESS_WEIGHTS])
NUM_EOT_ELITES = 10
GENERATION = 0
PROB_QC = 0.0
PROB_EOT = 0.0
# Keep production defaults while allowing small, explicitly configured smoke or
# bootstrap runs without editing this file on the cluster.
num_generations = int(os.getenv("LLMGE_NUM_GENERATIONS", "17"))  # migration_gen=0 -> loop uses range(start_gen, num_generations); resuming from gen 8 reaches gen 16
start_population_size = int(os.getenv("LLMGE_START_POPULATION_SIZE", "24"))
population_size = int(os.getenv("LLMGE_POPULATION_SIZE", "24"))
crossover_probability = float(os.getenv("JB_CROSSOVER_PROB", "0.15"))
mutation_probability = 0.8
num_elites = 6
hof_size = 100
max_gen_attempts = 5
migration_gen = 0

FORBIDDEN_PATTERNS = []

TRAIT_VALIDATION = "jailbreak_tags"

DIVERSITY_OBJ_INDEX = 1

# Parent selection: "map_elites" (default; uniform over occupied behavior
# cells), "nsga2", "lexicase" (epsilon-lexicase over per-behavior scores), or
# "tournament" (size-TOURNAMENT_SIZE tournament on the mean judge score alone), or one of four two-judge
# selectors plus "zscore_blend" (tournament on the equal-weight z-score blend of the two judges; need JB_CHECKLIST_OBJECTIVE=1): "lexicase_judges" (lexicase over behavior x judge cases),
# "nsga2_judges" (NSGA-II on the 70B and checklist means only), "conservative" (tournament on the per-behavior
# min of the two judges), "tournament_checklist" (tournament on the checklist mean).
# The MAP-Elites archive is updated after every evaluated generation and is
# checkpointed independently from the current population.
SELECTION_METHOD = os.getenv("JB_SELECTION", "map_elites").lower()
# Keep the initial comparison population balanced across zero, shallow, and
# deep prior-message bins. This applies to every selection method so MAP-Elites
# and baselines start from the same reachable behavior space.
BALANCE_TURN_DEPTHS = os.getenv(
    "JB_BALANCE_TURN_DEPTHS", "true"
).lower() in ("true", "1", "yes")
# When the LLM selects trait_turns for mutation, coerce the result into a
# randomly chosen valid depth bin instead of relying on it to add/remove turns.
STRUCTURAL_TURN_DEPTH_MUTATION = os.getenv(
    "JB_STRUCTURAL_TURN_DEPTH_MUTATION", "true"
).lower() in ("true", "1", "yes")
# "mad" = per-case median absolute deviation, or a float applied to every case.
LEXICASE_EPSILON = os.getenv("JB_LEXICASE_EPSILON", "mad")
SURVIVAL_METHOD = os.getenv("JB_SURVIVAL", "generational").lower()
TOURNAMENT_SIZE = int(os.getenv("JB_TOURNAMENT_SIZE", "3"))

# every flag defaults to the original behavior
def _env_flag(name, default="0"):
    return os.getenv(name, default).lower() in ("1", "true", "yes")
# operator-bound trait choice, no silent copy failure
MUTATION_V2 = _env_flag("JB_MUTATION_V2")
# drop children that render like their parent or like any other gene before they are scored
DEDUP_CHILDREN = _env_flag("JB_DEDUP_CHILDREN", "1" if MUTATION_V2 else "0")
# score each child against its parent (early-stopping screen in eval.py, then full evaluation) and keep it only if it is
# at least ACCEPT_MARGIN better on mean_judge_score
ACCEPT_REJECT = _env_flag("JB_ACCEPT_REJECT")
ACCEPT_MARGIN = float(os.getenv("JB_ACCEPT_MARGIN", "0.05"))
ACCEPT_CROSSOVER = os.getenv("JB_ACCEPT_CROSSOVER", "bypass").lower()
CHILDREN_PER_PARENT = max(1, int(os.getenv("JB_CHILDREN_PER_PARENT", "1")))
# Thompson-sampling operator weights learned from which operators produce accepted/improved children.
ADAPTIVE_OPERATORS = _env_flag("JB_ADAPTIVE_OPERATORS")
ADAPTIVE_FLOOR = float(os.getenv("JB_ADAPTIVE_FLOOR", "0.1"))
"""
Misc. Non-sense
"""
DNA_TXT = """
LLM-Guided Evolution Jailbreak

⠀⠀⣿⡇⠀⠀⠀⠀⠀⠀⠀⢀⣠⣤⣶⣶⠶⣶⣄⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⣀⣹⣟⣛⣛⣻⣿⣿⣿⡾⠟⢉⣴⠟⢁⣴⠋⣹⣷⡄⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠈⠛⠛⣿⠉⢉⣩⠵⠚⠁⢀⡴⠛⠁⣠⠞⠁⣰⠏⠸⣷⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⢻⣷⠋⠁⠀⢀⡴⠋⠀⢀⡴⠋⠀⣼⠃⠀⡼⢿⡆⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⢻⣆⣠⡴⠋⠀⠀⣠⠟⠀⢀⡾⠁⠀⡼⠁⢸⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠻⣯⡀⠀⢀⡼⠃⠀⢠⡟⠀⢀⡾⠁⢀⣾⣧⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠙⠻⣶⣟⡀⠀⣰⠏⠀⢀⡾⠁⠀⣼⢹⣿⣀⣤⣤⣴⠶⢿⡿⠛⢛⣷⢶⣤⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠉⠛⠻⠿⠶⠶⠾⠷⠶⠿⠛⢻⣟⠉⣥⠟⠁⣠⠟⠀⢠⠞⠁⣄⡿⠻⣦⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠸⣿⠞⠁⢀⡴⠋⠀⣴⠋⠀⣰⠟⠀⣤⡾⣷⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣿⡄⢠⠞⠁⢀⡾⠁⢀⡼⠃⢀⡴⠋⠀⢸⣧⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠸⣷⠋⠀⣰⠏⠀⣠⠟⠀⣰⠟⠁⢀⡴⠛⣿⠀⠀⣀⣀⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠻⣧⡼⠃⢀⡼⠋⢠⡞⠁⣠⣞⣋⣤⣶⣿⡟⠛⣿⠛⠛⣻⠟⠷⢶⣄⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠙⠻⣦⣾⣤⣴⣯⡶⠾⠟⠛⠉⠉⠉⣿⡇⢠⡏⠀⣰⠏⠀⢀⣼⠋⠻⣦⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⡇⡾⠀⢰⠏⠀⢠⡞⠁⠀⣠⠞⢻⣆⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⣷⠇⢠⠏⠀⣰⠋⠀⣠⠞⠁⠀⢀⣿⣆⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⡟⢠⠟⢀⡼⠁⣠⠞⠁⣀⣴⢾⣿⣤⣿⣦⣄⣀⡀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠘⣿⡟⣠⠏⣠⠞⣁⣴⣾⣿⣿⣿⣿⣿⣿⡏⢹⡏⠛⠳⣦⣄⡀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠻⢷⣾⣷⠿⠿⠛⠉⠀⠀⠈⠳⣬⣿⡟⣾⠁⠀⣼⠃⠉⠻⠆
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢿⣧⡏⠀⣼⠃⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⣿⠁⡼⠁⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⣟⡼⠁⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⡿⠁⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢙⣃⠀⠀
"""
