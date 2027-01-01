import os
import copy
import glob
import time
import string
import random
import pickle
import argparse
import numpy as np
import re
from deap import base, creator, tools
from deap.tools import HallOfFame, ParetoFront
from functools import partial
from src.selection import true_nsga2
from src.utils.print_utils import print_population, print_scores, box_print, print_job_info
from src import jobs
from src.llm_utils import DEFAULT_LLM_MODEL, split_file, validate_model, wait_for_llm_server
from src.cfg.constants import *

PROMPT_GLOB = PROMPTS if "PROMPTS" in globals() else "templates/Testing/Normal/**/*.txt"


def print_ancestry(data):
    for gene in data.keys():
        print(f'gene: {gene}')
        print(f"\t{data[gene]['GENES']}")
        print(f"\t{data[gene]['MUTATE_TYPE']}")

def resolve_prompt_glob(prompt_group_arg):
    """Resolve the prompt glob pattern from CLI input or defaults."""
    base_glob = PROMPT_GLOB
    if prompt_group_arg:
        cleaned = prompt_group_arg.strip()
        if cleaned.startswith('templates/') or cleaned.startswith('/'):
            candidate = cleaned
        else:
            candidate = os.path.join('templates', cleaned)
        if not candidate.endswith('.txt') and '*' not in candidate:
            candidate = os.path.join(candidate, '**', '*.txt')
        return candidate
    return base_glob

def update_ancestry(gene_id_child, gene_id_parent, ancestry, mutation_type=None, gene_id_parent2=None):
    """
    Updates the ancestry data for a given child gene based on its parent(s).

    Parameters
    ----------
    gene_id_child: 
        The ID of the child gene.
    gene_id_parent: 
        The ID of the first parent gene.
    ancestry: dict 
        The global data structure for ancestry.
    mutation_type: 
        The type of mutation (for the first part of the code). Default is None.
    gene_id_parent2: 
        The ID of the second parent gene (for the second part of the code). Default is None.

    Returns
    -------
    dict
        Ancestry dictionary
    """
    # Common part for both functionalities
    ancestry[gene_id_child] = copy.deepcopy(ancestry[gene_id_parent])
    # Handle the specifics for either part 1 or part 2
    if gene_id_parent2 is None:
        # Part 1 functionality
        ancestry[gene_id_child]['GENES'] = copy.deepcopy(ancestry[gene_id_parent]['GENES']) + [gene_id_child]
        ancestry[gene_id_child]['MUTATE_TYPE'] = copy.deepcopy(ancestry[gene_id_parent]['MUTATE_TYPE']) + [mutation_type]
    else:
        # Part 2 functionality
        cross_id = f'P:{gene_id_parent2}-C:{gene_id_child}'
        ancestry[gene_id_child]['GENES'] = copy.deepcopy(ancestry[gene_id_parent]['GENES']) + [cross_id]
        ancestry[gene_id_child]['MUTATE_TYPE'] = copy.deepcopy(ancestry[gene_id_parent]['MUTATE_TYPE']) + ["CrossOver"]
    return ancestry

def generate_template(PROB_EOT, GEN_COUNT, TOP_N_GENES, SOTA_ROOT, SEED_NETWORK, ROOT_DIR, llm_model):
    """Prepare a mutation prompt and its ancestry label.

    Ordinary prompts combine a template from ``PROMPT_GLOB`` with shared
    rules. Evolution of Thought (EoT) compares an elite option with the
    corresponding seed option. Both paths leave a slot for the code.

    Parameters
    ----------
    PROB_EOT : float
        Probability of using EoT after generation zero.
    GEN_COUNT : int
        Current generation. Values at or below zero force an ordinary prompt.
    TOP_N_GENES : sequence or None
        Elite individuals with gene IDs at index zero. Must be nonempty
        when EoT is selected.
    SOTA_ROOT : str or os.PathLike
        Problem directory passed by the caller. Currently unused.
    SEED_NETWORK : str or os.PathLike
        Seed module to read for the EoT comparison.
    ROOT_DIR : str or os.PathLike
        Repository root used to resolve templates and relative rules paths.
    llm_model : str
        Model identifier passed by the launcher. Currently unused in prompt selection.

    Returns
    -------
    template_txt : str
        Prompt text with a literal ``{}`` for the selected option.
    mute_type : str
        Ancestry label derived from the template filename, or ``EoT``.

    Raises
    ------
    FileNotFoundError
        If no ordinary template matches or a required source file is missing.
    """
    if (PROB_EOT > np.random.uniform()) and (GEN_COUNT > 0):
        print("\t‣ EoT")
        top_gene = np.random.choice([x[0] for x in TOP_N_GENES])
        parts_x = split_file(f"{VARIANT_DIR}/{MODEL}_{top_gene}.py")
        parts_y = split_file(SEED_NETWORK)
        parts = [(x.strip(), y.strip(), idx) for idx, (x, y) in enumerate(zip(parts_x[1:], parts_y[1:]))]
        random.shuffle(parts)
        for x, y, augment_idx in parts:
            if x.strip() != y.strip():
                break
        eot_template_path = os.path.join(ROOT_DIR, 'templates/EoT/EoT.txt')
        with open(eot_template_path, 'r') as file:
            eot_template_txt = file.read()
        template_txt = eot_template_txt.format(x, y, "{}")
        mute_type = "EoT"
    else:
        print("\t‣ Normal Prompts")
        prompt_templates = glob.glob(os.path.join(ROOT_DIR, PROMPT_GLOB), recursive=True)
        if not prompt_templates:
            raise FileNotFoundError(f"No prompt templates found with glob: {PROMPT_GLOB}")
        template_path = np.random.choice(prompt_templates)
        print(f"\t‣ Prompt template: {os.path.relpath(template_path, ROOT_DIR)}")
        mute_type = os.path.basename(template_path).split('.')[0]  # Assuming the file extension needs to be removed
        with open(template_path, 'r') as file:
            template_txt = file.read()
        rules_path = globals().get("CONSTANT_RULES_PATH", "templates/ConstantRules.txt")
        if not os.path.isabs(rules_path):
            rules_path = os.path.join(ROOT_DIR, rules_path)
        with open(rules_path, 'r') as file:
            rules_txt = file.read()
        template_txt = f'{template_txt}\n{rules_txt}'
    return template_txt, mute_type


def _generation_command(gene_id, parent_path, llm_model, temperature, second_parent=None):
    """Prepare a mutation or crossover and record its prompt and ancestry."""
    def parent_id(path):
        return os.path.basename(path).removeprefix(f"{MODEL}_").removesuffix(".py")

    apply_qc = PROB_QC > np.random.uniform()
    os.makedirs(VARIANT_DIR, exist_ok=True)
    output = os.path.join(VARIANT_DIR, f"{MODEL}_{gene_id}.py")
    if second_parent is None:
        prompt, mutation_type = generate_template(
            PROB_EOT, GEN_COUNT, TOP_N_GENES, SOTA_ROOT, SEED_NETWORK, ROOT_DIR, llm_model
        )
        if GEN_COUNT >= 0:
            update_ancestry(gene_id, parent_id(parent_path), GLOBAL_DATA_ANCESTRY, mutation_type)
        directory = os.path.join(OUTPUT_DIR, str(GENERATION))
        os.makedirs(directory, exist_ok=True)
        prompt_path = os.path.join(directory, f"{gene_id}_model.txt")
        with open(prompt_path, "w") as file:
            file.write(prompt)
        operator = f"src/llm_mutation.py {parent_path} {output} {prompt_path}"
    else:
        update_ancestry(gene_id, parent_id(parent_path), GLOBAL_DATA_ANCESTRY,
                        gene_id_parent2=parent_id(second_parent))
        operator = f"src/llm_crossover.py {parent_path} {second_parent} {output}"
    return (f"uv run python {operator} --top_p 0.1 --temperature {temperature} "
            f"--apply_quality_control '{apply_qc}' --llm_model {llm_model}")


def _start_generation(gene_id, parent_path, llm_model, temperature, second_parent=None):
    """Start a candidate and record the same job fields for all three operators."""
    if not wait_for_llm_server():
        raise jobs.JobError(f"Inference unavailable for candidate {gene_id}")
    command = _generation_command(gene_id, parent_path, llm_model, temperature, second_parent)
    directory = os.path.join(OUTPUT_DIR, str(GENERATION))
    job = jobs.submit_generation(directory, gene_id, command)
    job.update(status="DELAYED_CHECK", fitness=None, start_time=time.time())
    GLOBAL_DATA[gene_id] = job
    if not DELAYED_CHECK:
        return _finish_generation(job)


def _finish_generation(job):
    """Resolve immediate and deferred candidates using the same completion check."""
    success = jobs.wait_for_generation(job)
    job["status"] = "subbed file" if success else "completed"
    if not success:
        job["fitness"] = INVALID_FITNESS_MAX
    return success


def generate_random_string(length=20):
    # Define the characters that can be used in the string
    characters = string.ascii_letters + string.digits
    # Prefix the random suffix so the identifier starts with a letter.
    random_string = ''.join(random.choice(characters) for i in range(length))
    random_string = 'xXx'+random_string
    return random_string


def create_individual(container, llm_model, temp_min=0.05, temp_max=0.4):
    """Generate one seed variant and register its ancestry.

    Parameters
    ----------
    container : callable
        DEAP individual constructor accepting a list containing one gene ID.
    llm_model : str
        Inference model requested for the mutation.
    temp_min : float, optional
        Lower temperature bound, default 0.05.
    temp_max : float, optional
        Upper temperature bound, default 0.4.

    Returns
    -------
    DEAP individual
        Individual with an unscored gene ID. With delayed checks,
        :func:`delayed_creation_check` resolves the generation job.

    Raises
    ------
    src.jobs.JobError
        If inference is unavailable or execution fails.
    """
    box_print("Create Individual", print_bbox_len=60, new_line_end=False)
    gene_id = generate_random_string(length=24)
    temperature = round(random.uniform(temp_min, temp_max), 2)
    _start_generation(gene_id, SEED_NETWORK, llm_model, temperature)
    GLOBAL_DATA_ANCESTRY[gene_id] = {'GENES': [gene_id], 'MUTATE_TYPE': ["CREATED"]}
    return container([gene_id])


def submit_run(gene_id):
    """Request one evaluation and save its job record for fitness collection.

    Parameters
    ----------
    gene_id : str
        ID of a generated variant already registered in ``GLOBAL_DATA``.

    Returns
    -------
    None
        Updates the candidate's status, evaluation start time and job fields.

    Raises
    ------
    src.jobs.JobError
        If evaluation cannot start or a worker terminates abnormally.
        The candidate remains unscored.
    """
    model = RUNLINE_TMP.format(MODEL, gene_id)
    command = EVAL_RUNLINE.format(TRAIN_FILE, model, VARIANT_DIR=VARIANT_DIR)
    directory = os.path.join(OUTPUT_DIR, str(GENERATION))
    evaluation = jobs.submit_evaluation(directory, gene_id, command)
    GLOBAL_DATA[gene_id].update(evaluation, status="running eval", eval_start_time=time.time())


def evalModel(individual):
    gene_id = individual[0]
    # Fitness is collected asynchronously by check_and_update_fitness.
    return None

def check4model2run(gene_id):
    print(f'Checking for: SOTA_ROOT {VARIANT_DIR}/{MODEL}_{gene_id}.py')
    check_exist = f'{VARIANT_DIR}/{MODEL}_{gene_id}.py'
    
    # Check if the model file exists
    if not os.path.isfile(check_exist):
        print(f'\t☠ Model file does not exist for gene_id: {gene_id}, skipping evaluation.')
        GLOBAL_DATA[gene_id]['status'] = 'completed'
        GLOBAL_DATA[gene_id]['fitness'] = INVALID_FITNESS_MAX
        return

    if GLOBAL_DATA[gene_id]['status'] != 'running eval':
        submit_run(gene_id)


def check4results(gene_id):
    """Collect the objective values for a finished candidate.

    Parameters
    ----------
    gene_id : str
        ID of the candidate whose evaluation was submitted.

    Returns
    -------
    None
        Pending work stays unscored. A rejected candidate gets invalid
        fitness and a successful one gets the scores in objective order.

    Raises
    ------
    src.jobs.JobError
        If execution failed before a candidate outcome was available.
    OSError
        If the evaluation log or score file cannot be read.
    ValueError
        If a reported score is not numeric.
    """
    job_done = jobs.evaluation_status(GLOBAL_DATA[gene_id])
    if job_done is True:
        # Evaluators publish scores under the problem directory.
        results_path = f'{SOTA_ROOT}/results/{gene_id}_results.csv'
        with open(results_path, 'r') as file:
            lines = file.readlines()
        # The final row must be numeric, even if the file includes a header.
        results = lines[-1].strip() if len(lines) > 1 else lines[0].strip()
        results = results.split(',')
        fitness = [float(r.strip()) for r in results]
        # Objective order follows FITNESS_WEIGHTS.
        fitness = [fitness[i] for i in range(len(FITNESS_WEIGHTS))]
        fitness = tuple(fitness)
        
        GLOBAL_DATA[gene_id]['status'] = 'completed'
        GLOBAL_DATA[gene_id]['fitness'] = fitness
    elif job_done is False:
        GLOBAL_DATA[gene_id]['status'] = 'completed'
        GLOBAL_DATA[gene_id]['fitness'] = INVALID_FITNESS_MAX


def check_and_update_fitness(population, timeout=EVAL_NO_PROGRESS_TIMEOUT_SECONDS, loop_delay=60):
    """Poll candidate creation and evaluation until no jobs remain pending.

    Parameters
    ----------
    population : sequence of DEAP individuals
        Candidates to update in place. Each holds a gene ID at index zero.
        Individuals with a valid score keep it. Only unscored individuals
        receive the pending placeholder. A completed result for the same
        gene ID can be reused from the current run's history.
    timeout : float, optional
        Seconds to wait from evaluation submission, or from the initial job
        start if evaluation has yet to begin. Defaults to
        ``EVAL_NO_PROGRESS_TIMEOUT_SECONDS``.
    loop_delay : float, optional
        Seconds between passes while jobs remain pending. Defaults to 60.

    Returns
    -------
    None
        Updates individual fitness values and ``GLOBAL_DATA``. Completed jobs
        reuse stored scores. A timeout assigns invalid fitness and requests
        cancellation of the associated evaluation, if pending.

    Raises
    ------
    src.jobs.JobError
        If a worker fails to start or aborts during evaluation.
    """
    box_print("SUBMITTING MODELS CREATED BY LLM")
    count = 0
    while True:
        box_print(f"Checking Model Runs: {count}", print_bbox_len=60, new_line_end=False)
        all_done = True
        for ind in population:
            # DEAP treats even the pending sentinel as a valid tuple.
            if not ind.fitness.valid:
                ind.fitness.values = PLACEHOLDER_FITNESS
            if ind.fitness.values != PLACEHOLDER_FITNESS:
                continue

            gene_id = ind[0]
            if gene_id not in GLOBAL_DATA:
                previous = GLOBAL_DATA_HIST.get(gene_id)
                if previous and previous["status"] == "completed" and previous.get("fitness") is not None:
                    GLOBAL_DATA[gene_id] = previous.copy()
                else:
                    ind.fitness.values = INVALID_FITNESS_MAX
                    continue

            job = GLOBAL_DATA[gene_id]
            if job["status"] == "subbed file":
                check4model2run(gene_id)
            if job["status"] == "running eval":
                check4results(gene_id)

            if job["status"] == "completed":
                ind.fitness.values = job["fitness"]
            elif time.time() - job.get("eval_start_time", job["start_time"]) > timeout:
                print(f"Timeout for gene ID {gene_id} after {timeout} seconds without evaluation result")
                jobs.cancel_evaluation(job, f"no evaluation result for {timeout} seconds")
                ind.fitness.values = INVALID_FITNESS_MAX
                job.update(status="FAILED: TIMEOUT", fitness=INVALID_FITNESS_MAX)
            elif job["status"] != "running eval":
                ind.fitness.values = INVALID_FITNESS_MAX
                job.update(status="completed", fitness=INVALID_FITNESS_MAX)
            else:
                print(f"Still waiting on gene {gene_id}", flush=True)
                print_job_info(job)
                all_done = False
        if all_done:
            box_print("Evaluated All Genes", print_bbox_len=60)
            break  # All jobs are done or timed out
            
        print('Delayed...', flush=True)
        time.sleep(loop_delay)  # Wait some time before checking again
        count+=1
        
def _set_gene_id(ind, gene_id):
    """Invalidate only the copy whose gene ID actually changes."""
    if ind[0] != gene_id:
        ind[0] = gene_id
        del ind.fitness.values


def update_individual(ind, new_gene_id, old_gene_id=None, process_success=True, process_type='Mutation'):
    """Choose the child's ID on success or restore the parent's ID on failure.

    Parameters
    ----------
    ind : DEAP individual
        Candidate whose first element is updated when an ID is selected.
    new_gene_id : str
        Child ID. Failure removes its entry from ``GLOBAL_DATA``.
    old_gene_id : str, optional
        Parent ID to restore on failure. Its evaluation remains available
        to other copies of the parent.
    process_success : bool, optional
        Whether the operation succeeded. Defaults to True.
    process_type : str, optional
        Log label. The default ``Mutation`` prints “Mutated”. Other values
        print “Mated”.

    Returns
    -------
    DEAP individual
        The input individual, updated in place. A changed ID clears its
        fitness until the evolutionary loop retrieves or recomputes the score.
        Failure without a parent ID leaves the individual unchanged.
    """
    operation = 'Mutated' if process_type == 'Mutation' else 'Mated'

    if process_success:
        _set_gene_id(ind, new_gene_id)
        print(f'\t☑ {operation}: {new_gene_id}')
    else:
        print(f'\t☠ Failed {operation}: {new_gene_id}')
        GLOBAL_DATA.pop(new_gene_id, None)
        if old_gene_id is not None:
            _set_gene_id(ind, old_gene_id)

    return ind


def _finish_variation(offspring, process_type):
    """Resolve each provisional child against its own parent."""
    if DELAYED_CHECK:
        for ind in offspring:
            child_id = ind[0]
            job = GLOBAL_DATA.get(child_id)
            if job and job["status"] == "DELAYED_CHECK":
                success = _finish_generation(job)
                update_individual(ind, child_id, LINKED_GENES[child_id], success, process_type)
    return offspring


def delayed_mate_check(offspring):
    """Resolve pending crossover jobs and restore parents for failed children.

    Parameters
    ----------
    offspring : list of DEAP individuals
        Candidates whose provisional child IDs identify crossover jobs.

    Returns
    -------
    list
        The same list with each candidate updated in place.

    Raises
    ------
    src.jobs.JobError
        If execution fails while waiting for a candidate.
    """
    return _finish_variation(offspring, "Mating")


def delayed_creation_check(offspring):
    """Resolve the pending candidates in a newly created population.

    Parameters
    ----------
    offspring : list
        Initial individuals with job records in ``GLOBAL_DATA``.

    Returns
    -------
    list
        The same population with its generation jobs resolved.

    Raises
    ------
    src.jobs.JobError
        If execution fails while waiting for a candidate.
    """
    if DELAYED_CHECK:
        for individual in offspring:
            job = GLOBAL_DATA.get(individual[0])
            if job and job["status"] == "DELAYED_CHECK":
                _finish_generation(job)
    return offspring


def delayed_mutate_check(offspring):
    """Resolve pending mutation jobs and restore parents for failed children.

    Parameters
    ----------
    offspring : list of DEAP individuals
        Candidates whose provisional child IDs identify mutation jobs.

    Returns
    -------
    list
        The same list with each candidate updated in place.

    Raises
    ------
    src.jobs.JobError
        If execution fails while waiting for a candidate.
    """
    return _finish_variation(offspring, "Mutation")


def customCrossover(ind1, ind2, llm_model):
    """Generate one child per parent and update both selected copies in place.

    Parameters
    ----------
    ind1 : DEAP individual
        First parent copy, which supplies the first child's fixed prefix.
    ind2 : DEAP individual
        Second parent copy, which supplies the second child's fixed prefix.
    llm_model : str
        Model identifier passed to both crossover jobs.

    Returns
    -------
    tuple of DEAP individuals
        The two input copies. Each changed gene ID invalidates only that
        copy's fitness. With delayed checks, child IDs remain provisional
        until ``delayed_mate_check`` resolves the jobs.

    Raises
    ------
    src.jobs.JobError
        If inference is unavailable or execution fails.
    """
    def combine_elements(ind1, ind2, llm_model, temp_min=0.05, temp_max=0.1):
        print(f'Mating: {ind1[0]} and {ind2[0]}')
        temperature = round(random.uniform(temp_min, temp_max), 2)
        child_id = generate_random_string(length=24)
        success = _start_generation(child_id, f'{VARIANT_DIR}/{MODEL}_{ind1[0]}.py',
                                    llm_model, temperature, f'{VARIANT_DIR}/{MODEL}_{ind2[0]}.py')
        return child_id, success

    new_gene_id1, success1 = combine_elements(ind1, ind2, llm_model)
    new_gene_id2, success2 = combine_elements(ind2, ind1, llm_model)
    
    if DELAYED_CHECK:
        LINKED_GENES[new_gene_id1] = ind1[0]
        LINKED_GENES[new_gene_id2] = ind2[0]
        _set_gene_id(ind1, new_gene_id1)
        _set_gene_id(ind2, new_gene_id2)
        return ind1, ind2

    offspring1 = update_individual(ind1, new_gene_id1, old_gene_id=ind1[0], 
                                   process_success=success1, process_type='Mating')
    
    offspring2 = update_individual(ind2, new_gene_id2, old_gene_id=ind2[0], 
                                   process_success=success2, process_type='Mating')

    return offspring1, offspring2

def customMutation(individual, llm_model, indpb, temp_min=0.02, temp_max=0.35):
    """Submit a mutation of the parent module at a sampled temperature.

    Parameters
    ----------
    individual : DEAP individual
        Parent with its gene ID at index zero. The operation can replace
        this ID in place.
    llm_model : str
        Model identifier passed to the mutation script.
    indpb : float
        Registered DEAP argument, currently unused. The evolution loop
        applies ``mutation_probability`` before calling this function.
    temp_min : float, optional
        Lower bound for uniform temperature sampling. Defaults to 0.02.
    temp_max : float, optional
        Upper bound for sampling. Defaults to 0.35. The sampled temperature
        is rounded to two decimal places.

    Returns
    -------
    DEAP individual
        The input individual with the child ID on success or parent ID on failure.
        With delayed checks, the child ID is provisional until verification.

    Raises
    ------
    src.jobs.JobError
        If inference is unavailable or execution fails.
    """
    print('customMutation, llm_model:', llm_model)

    old_gene_id = individual[0]
    new_gene_id = generate_random_string(length=24)
    print(f'Mutating: {old_gene_id} and Replacing with: {new_gene_id}')
    temperature = round(random.uniform(temp_min, temp_max), 2)
    success = _start_generation(new_gene_id, f'{VARIANT_DIR}/{MODEL}_{old_gene_id}.py',
                                llm_model, temperature)
    if DELAYED_CHECK:
        LINKED_GENES[new_gene_id] = old_gene_id
        _set_gene_id(individual, new_gene_id)
        return individual

    return update_individual(individual, new_gene_id, old_gene_id,
                             process_success=success, process_type='Mutation')


def remove_duplicates(population):
    unique_individuals = []
    seen_chromosomes = set()

    for individual in population:
        # Convert chromosome to a tuple since lists are not hashable
        chromosome = tuple(individual)  
        if chromosome not in seen_chromosomes:
            unique_individuals.append(individual)
            seen_chromosomes.add(chromosome)

    return unique_individuals

# --- Checkpoint Functions --- #
def save_checkpoint(gen, folder_name="checkpoints", global_path=None, checkpoint_data=None):
    os.makedirs(folder_name, exist_ok=True)

    if global_path is not None:
        os.makedirs(global_path, exist_ok=True)
        global_file = os.path.join(global_path, f'global_gen_{gen}.pkl')
        if os.path.exists(global_file):
            with open(global_file, "rb") as file:
                try:
                    stored_global_data = pickle.load(file)
                except EOFError:
                    stored_global_data = {}  
        else:
            stored_global_data = {}


        print("ASSIGNING STORED GLOBAL DATA")

        if stored_global_data:
            print("Global data found, updating to file")
            stored_global_data["GLOBAL_DATA"].update(GLOBAL_DATA)
            stored_global_data["GLOBAL_DATA_HIST"].update(GLOBAL_DATA_HIST)
            stored_global_data["GLOBAL_DATA_ANCESTRY"].update(GLOBAL_DATA_ANCESTRY)
        else:
            print("No global data found, saving to a new file")
            stored_global_data = {
                "GLOBAL_DATA": GLOBAL_DATA,
                "GLOBAL_DATA_HIST": GLOBAL_DATA_HIST,
                "GLOBAL_DATA_ANCESTRY": GLOBAL_DATA_ANCESTRY
            }

        with open(global_file, 'wb') as file:
            pickle.dump(stored_global_data, file)
        print(f'Global data saved as {global_file}')

    if checkpoint_data is None:
        checkpoint_data = {
            "population": population,
            "hof": hof, 
        }
    filename = os.path.join(folder_name, f'checkpoint_gen_{gen}.pkl')
    with open(filename, 'wb') as file:
        pickle.dump(checkpoint_data, file)
    print(f"Population data saved as {filename}")

GEN_PATTERNS = {
    "checkpoint": re.compile(r"^checkpoint_gen_(\d+)\.pkl$"),
    "global": re.compile(r"^global_gen_(\d+)\.pkl$"),
}

def extract_generation(filename, kind):
    """Parse generation number from a checkpoint/global filename; return None if it doesn't match."""
    matcher = GEN_PATTERNS[kind].match(os.path.basename(filename))
    return int(matcher.group(1)) if matcher else None

def load_checkpoint(folder_name="checkpoints", checkpoint_file=None, global_path="checkpoints", global_file=None):
    if not os.path.exists(folder_name) or not os.path.exists(global_path):
        print("Path does not exist, returning none for checkpoints")
        return None, None, None

    population_data = None
    start_gen = 0
    global_data = {}

    if checkpoint_file is None:
        checkpoint_candidates = [f for f in os.listdir(folder_name) if extract_generation(f, "checkpoint") is not None]
        checkpoint_files = sorted(checkpoint_candidates, key=lambda f: extract_generation(f, "checkpoint"), reverse=True)
        checkpoint_file = checkpoint_files[0] if checkpoint_files else None
    if checkpoint_file:
        filepath = os.path.join(folder_name, checkpoint_file)
        with open(filepath, 'rb') as file:
            population_data = pickle.load(file)
        print(f"Loaded population data from {filepath}")
        start_gen = extract_generation(checkpoint_file, "checkpoint") + 1

    if global_file is None:
        global_candidates = [f for f in os.listdir(global_path) if extract_generation(f, "global") is not None]
        global_files = sorted(global_candidates, key=lambda f: extract_generation(f, "global"), reverse=True)
        global_file = global_files[0] if global_files else None
    if global_file:
        filepath = os.path.join(global_path, global_file)
        with open(filepath, 'rb') as file:
            global_data = pickle.load(file)
        print(f"Loaded global data from {filepath}")

    return population_data, start_gen, global_data

def create_population(n, llm_model):
    individual_func = partial(toolbox.individual, llm_model=llm_model)
    return tools.initRepeat(list, individual_func, n)

# Define the problem
creator.create("FitnessMulti", base.Fitness, weights=FITNESS_WEIGHTS)  # Adjust weights as needed
creator.create("Individual", list, fitness=creator.FitnessMulti, file_id=None)

# Initialize the toolbox
toolbox = base.Toolbox()
toolbox.register("individual", create_individual, creator.Individual)
toolbox.register("population", create_population)
toolbox.register("evaluate", evalModel)
toolbox.register("mate", customCrossover)
toolbox.register("mutate", customMutation, indpb=0.2)
toolbox.register("select", true_nsga2)

GEN_COUNT = -1
TOP_N_GENES = None
LINKED_GENES = {}
GLOBAL_DATA = {}
GLOBAL_DATA_HIST = {}
GLOBAL_DATA_ANCESTRY = {}
GLOBAL_DATA_ANCESTRY[MODEL] = {'GENES':[MODEL], 'MUTATE_TYPE':["CREATED"]}

def main():
    """Start or resume the evolutionary loop using command-line arguments.

    Returns
    -------
    None
        Updates the population, fitness records and ancestry in memory.
        Writes population and global state checkpoints after each generation.

    Raises
    ------
    RuntimeError
        If no valid parents remain after one replacement batch or a worker aborts.
    SystemExit
        If command-line parsing exits or the model configuration is invalid.
    """
    global PROMPT_GLOB, GEN_COUNT, GENERATION, TOP_N_GENES, LINKED_GENES
    global GLOBAL_DATA, GLOBAL_DATA_HIST, GLOBAL_DATA_ANCESTRY, population, hof

    # make output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    parser = argparse.ArgumentParser(description='Run Generation')
    # Add arguments
    parser.add_argument('--checkpoints', type=str, help='Save Dir')
    parser.add_argument('--llm_model', type=str, help='Which LLM to use', default=DEFAULT_LLM_MODEL)
    parser.add_argument('--global_path', type=str, help='Path to global variables', default=OUTPUT_DIR)
    parser.add_argument('--prompt_group', type=str, help='Prompt group or glob (relative to templates/)', default=None)
    # Parse the arguments
    args = parser.parse_args()
    llm_model = args.llm_model
    try:
        validate_model(llm_model)
    except ValueError as exc:
        parser.error(str(exc))

    PROMPT_GLOB = resolve_prompt_glob(args.prompt_group)

    print(DNA_TXT)
    print("ISLAND llm_model: ", llm_model)
    print(f"Prompt glob: {PROMPT_GLOB}")

    population_data, start_gen, global_data = load_checkpoint(folder_name=args.checkpoints, global_path=args.global_path)
    if population_data:
        box_print("CHECKPOINT LOADED")
        GLOBAL_DATA = global_data["GLOBAL_DATA"]
        GLOBAL_DATA_HIST = global_data["GLOBAL_DATA_HIST"]
        GLOBAL_DATA_ANCESTRY = global_data["GLOBAL_DATA_ANCESTRY"]
        population = population_data["population"]
        hof = population_data["hof"]
    else:
        # Create an initial population
        start_gen = 1
        box_print("CREATING POPULATION FROM SEED CODE")
        population = toolbox.population(n=start_population_size, llm_model=llm_model)
        box_print("Batch Checking Created Genes", print_bbox_len=60, new_line_end=False)
        delayed_creation_check(population)
        hof = tools.ParetoFront()

    # A resumed population may already carry completed scores.
    check_and_update_fitness(population)
    # Evolution
    for gen in range(start_gen, num_generations if migration_gen == 0 else ((start_gen + migration_gen - 1) // migration_gen) * migration_gen + 1):
        GENERATION = gen
        box_print(f"STARTING GENERATION: {gen}", new_line_end=False)
        print_population(population, GLOBAL_DATA)
        population = [ind for ind in population if ind.fitness.values != INVALID_FITNESS_MAX]

        # Spend at most one additional seed batch, and only for an empty pool.
        if not population:
            print(f"No valid parents. Trying one batch of {start_population_size} new candidates.")
            GEN_COUNT = -1
            TOP_N_GENES = None
            population = toolbox.population(n=start_population_size, llm_model=llm_model)
            delayed_creation_check(population)
            check_and_update_fitness(population)
            population = [ind for ind in population if ind.fitness.values != INVALID_FITNESS_MAX]
            if not population:
                raise RuntimeError(f"Generation {gen} has no valid parents after one replacement batch")

        GEN_COUNT = gen
        TOP_N_GENES = tools.selSPEA2(population, min(NUM_EOT_ELITES, len(population)))
        box_print("Selection", print_bbox_len=60, new_line_end=False)
        elites = tools.selSPEA2(population, min(num_elites, len(population)))
        offspring = toolbox.select(population, population_size)
        print(f"Selected {len(offspring)} parents from {len(population)} valid candidates, "
              f"preserving {len(elites)} elites")
        print_population(offspring, GLOBAL_DATA)

        # Clone the selected individuals
        offspring = list(map(toolbox.clone, offspring))
        GLOBAL_DATA_HIST.update(GLOBAL_DATA)

        # Apply crossover on the offspring
        box_print("Mating", print_bbox_len=60, new_line_end=False)
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if child1[0] != child2[0] and random.random() < crossover_probability:
                toolbox.mate(child1, child2, llm_model=llm_model)
                
        box_print("Batch Checking Mated Genes", print_bbox_len=60, new_line_end=False)       
        offspring = delayed_mate_check(offspring)
        print_population(offspring, GLOBAL_DATA)
        
        # Apply mutation on the offspring
        box_print("Mutating", print_bbox_len=60, new_line_end=False)
        for mutant in offspring:
            if random.random() < mutation_probability:
                toolbox.mutate(individual=mutant, llm_model=llm_model)
                
        box_print(f"GLOBAL_DATA_ANCESTRY", new_line_end=False)
        print_ancestry(GLOBAL_DATA_ANCESTRY)
                
        box_print("Batch Checking Mutated Genes", print_bbox_len=60, new_line_end=False)
        offspring = delayed_mutate_check(offspring)
        print_population(offspring, GLOBAL_DATA)
        
        parent_ids = {ind[0] for ind in population}
        if not any(ind[0] not in parent_ids for ind in offspring):
            print("Variation produced no new gene IDs. Check operator probabilities and job failures.")
        # Restore unchanged elites after variation.
        offspring.extend(elites)
        # After merging the offspring and the elites
        offspring = remove_duplicates(offspring)
        # Unchanged copies and elites keep their scores across variation.
        check_and_update_fitness(offspring)
        GLOBAL_DATA_HIST.update(GLOBAL_DATA)
        # Replace the old population with the offspring
        population[:] = offspring
        # Gather all the fitnesses in one list and print the stats
        print_scores(population, FITNESS_WEIGHTS)
        hof.update(population)
        save_checkpoint(gen, folder_name=args.checkpoints, global_path=args.global_path)
        LINKED_GENES = {}
        # mutate x prompts
        # mutate_prompts()

        best_ind = tools.selBest(population, 1)[0]
        print(f"Finished Generation {gen}")
        print(f"Best Individual: {best_ind}")
        print(f"Best Fitness: {best_ind.fitness.values}")
        
    print("-- End of Era --")


if __name__ == "__main__":
    main()
