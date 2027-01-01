Integrate a seed and evaluator
==============================

Before choosing a file layout, define what one candidate represents,
which changes are valid and how you will compare two candidates. For
example, a prompt experiment might keep a target model and evaluation
cases fixed while varying the prompt text. A classifier experiment might
keep the data split fixed while varying the learning algorithm.

The steps below describe the Python operators and result files in this
checkout. Use :doc:`set_up_testing_env` to try the ``sota/Titanic`` example.
If your candidates are text, decide how to vary the text and score its
effects before adapting these operators. The classifier interface and
option markers are specific to the implementation described below.

1. Define the seed
------------------

Put the problem's model, preprocessing and evaluator together under
``sota/``. Preserve the public interface the evaluator calls. For Titanic
this means a no-argument ``Model`` with ``fit`` and ``predict`` methods.

Mark editable regions with the exact delimiter ``# --OPTION--``.
Mutation chooses one segment after the first delimiter. Leave required
imports and other fixed code before it. Keep segment order consistent
across parents because crossover pairs segments by position. Crossover
replaces the selected option in the first parent and keeps its note,
prefix and other options. Only explicitly marked prompt history from
the second parent is prepended.

2. Match the configuration
--------------------------

Inspect the target of ``src/cfg/constants.py`` before changing a run.
Use ``src/cfg/constants_titanic.py`` as a reference. Keep the following
settings consistent in the configuration used by every process.

* ``SOTA_ROOT`` and ``SEED_NETWORK`` locate the problem and seed.
* ``VARIANT_DIR`` and ``MODEL`` determine candidate paths of the form
  ``{VARIANT_DIR}/{MODEL}_{gene_id}.py``.
* ``TRAIN_FILE`` and ``EVAL_RUNLINE`` specify the evaluator and its arguments.
  Check the actual command built by ``submit_run`` in ``src/run_improved.py``.
* ``FITNESS_WEIGHTS`` gives the number, order and direction of objectives.
  Negative weights minimize. Titanic minimizes both error counts.

Let the trainer or evaluator choose a device where the job runs. Keep
hardware probes out of the :doc:`configuration <api_docs/constants>`
so the controller can run on a different machine.

3. Return a result
------------------

Evaluate both the seed and a named variant directly. For each candidate
write ``{SOTA_ROOT}/results/{gene_id}_results.csv`` before printing
``job done``. ``check4results`` parses the last line as comma-separated floats
and uses the first value for each configured weight, in order. Keep
labels in the header. A Titanic example with illustrative counts is

.. code-block:: text

   fp_count,fn_count
   17,21

Verify the file name, number of columns and objective order with known
predictions. Test a failing variant too. A Python exception in a candidate
normally leads to invalid fitness. The :doc:`job module <api_docs/jobs>`
raises :exc:`src.jobs.JobError` on a failed submission or detected worker
abort, leaving the candidate unscored. Missing or malformed score files
can also break collection.

On a fresh run or restart, the evolutionary loop excludes failed evaluations
before choosing elites and parents. It keeps up to ``num_elites`` valid
candidates and selects ``population_size`` parents for variation. When at
least two candidates are available, each tournament draws two different
candidates. The :func:`parent selector <src.selection.true_nsga2>`
ranks the full valid pool by Pareto front before drawing pairs. The
candidate on the better front wins, even if neither contestant directly
dominates the other. Within a front, the larger crowding distance wins.
Exact ties are broken at random. Independent tournaments let a candidate
win any number of slots, including both slots in a crossover pair.

This follows the NSGA-II tournament rule for choosing parents. The
evolutionary loop uses SPEA2 to preserve elites separately and adds
them to the offspring after variation.

For example, three valid candidates can fill eight parent slots. The loop
skips crossover between copies of the same gene and applies the
configured mutation probability to each copy, even with a single parent.
Repeated IDs are collapsed after variation, so eight slots do not guarantee
eight new candidates. With no valid parents, the loop tries one extra
batch of ``start_population_size`` candidates and stops with an error if
that batch also fails.

Within a run, the loop reuses completed scores by gene ID. If selection
chooses a parent twice, changing one copy clears only that copy's fitness.
The unchanged copy keeps its score. A failed mutation or crossover restores
the parent ID and reuses its completed score when available. A new child
with no score still needs evaluation.

Resume a checkpoint only with the same data, evaluator, objectives and
seed settings. The loop does not check for changes to those settings
or repair scores already lost in older checkpoints.

4. Check prompts and execution
------------------------------

Choose templates appropriate to the problem. A mutation prompt needs a
literal ``{}`` for the selected code. Check ``templates/README.md`` and
the ordinary prompt rules as well as crossover and Evolution of Thought
templates. Validate one generated program in an isolated environment
before scaling up. Record the configuration, model, prompt group, data
split and random seeds with the results.
