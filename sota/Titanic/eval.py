import argparse
import importlib
import os
from os.path import join as pj
from pathlib import Path as p
import random
import sys

import numpy as np


def create_save_dir(save_root):
    if not p(save_root).exists():
        p(save_root).mkdir(exist_ok=True, parents=True)    

    n = []
    for exp_dir in p(save_root).iterdir():
        if exp_dir.is_dir():
            exp_name = exp_dir.name
            i = -1
            while exp_name[i].isdigit():
                i -= 1
            i += 1
            if i != 0:
                n.append(int(exp_name[i:]))
    
    if len(n) == 0:
        save_dir = pj(save_root, "exp1")
    else:
        save_dir = f"{save_root}/exp{sorted(n)[-1] + 1}"
    
    return save_dir


def get_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="model", help="model for the seed or model_<id> for a variant")
    parser.add_argument('--save_dir', type=str, default="trained", help="parent for per-ID working directories (no model is saved)")
    parser.add_argument('--random_seed', type=int, default=42, help="random seed to use for deterministic evaluation")
    parser.add_argument('--variant_dir', type=str, default='models', help="directory containing the variant module")
    parser.add_argument('--results_dir', type=p, default=p("results"), help="directory for score CSVs")
    return parser.parse_args(argv)


def candidate_id(module_name):
    """Map a model module name to its results identifier.

    Parameters
    ----------
    module_name : str
        Import name without the file extension, either ``model`` or ``model_<id>``.

    Returns
    -------
    str
        The reserved ID ``seed`` for ``model``, otherwise the complete suffix
        after the first underscore.

    Raises
    ------
    ValueError
        If the name is malformed or the variant uses a case-insensitive
        spelling of the reserved ID.
    """
    if module_name == "model":
        return "seed"
    prefix, _, gene_id = module_name.partition("_")
    if prefix != "model" or not gene_id or not module_name.isidentifier() or gene_id.casefold() == "seed":
        raise ValueError(f"Expected model or model_<id> with a non-seed ID, got {module_name!r}")
    return gene_id


def evaluate(module_name, variant_dir, random_seed):
    """Fit one Titanic model and count validation errors.

    Run from the Titanic problem directory so that
    ``data/processed_train.csv`` resolves correctly.

    Parameters
    ----------
    module_name : str
        Import name of the seed or variant module defining ``Model``.
    variant_dir : str or os.PathLike
        Directory containing variant modules. The seed loads from the
        evaluator's directory regardless of this argument.
    random_seed : int
        Seed for Python and NumPy. The 20% validation split always uses
        random state zero.

    Returns
    -------
    fp_count : numpy.integer
        Number of non-survivors predicted to survive.
    fn_count : numpy.integer
        Number of survivors predicted to die.

    Raises
    ------
    FileNotFoundError
        If the requested module or processed training data is missing.
    ImportError
        If the imported module resolves to a different file.
    """
    import pandas as pd
    import sklearn.metrics
    from sklearn.model_selection import train_test_split

    random.seed(random_seed)
    np.random.seed(random_seed)
    directory = p(__file__).resolve().parent if module_name == "model" else p(variant_dir).resolve()
    module_file = directory / f"{module_name}.py"
    if not module_file.is_file():
        raise FileNotFoundError(module_file)
    sys.path.insert(0, str(directory))
    try:
        model_module = importlib.import_module(module_name)
        if p(model_module.__file__).resolve() != module_file.resolve():
            raise ImportError(f"Expected the model from {module_file}")
        train_df = pd.read_csv("data/processed_train.csv")
        X_train, X_val, y_train, y_val = train_test_split(
            train_df.drop("Survived", axis=1), train_df["Survived"], test_size=0.2, random_state=0
        )
        model = model_module.Model()
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        matrix = sklearn.metrics.confusion_matrix(y_val, predictions)
        return matrix[0, 1], matrix[1, 0]
    finally:
        sys.path.remove(str(directory))


def main(argv=None):
    args = get_args(argv)
    gene_id = candidate_id(args.model)
    create_save_dir(p(args.save_dir) / gene_id)
    fp_count, fn_count = evaluate(args.model, args.variant_dir, args.random_seed)
    print(fp_count, fn_count)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    filename = args.results_dir / f"{gene_id}_results.csv"
    filename.write_text(f"fp_count,fn_count\n{fp_count},{fn_count}")
    print(f"results have been written to {filename.resolve()}")
    print("job done")


if __name__ == "__main__":
    os.chdir(p(__file__).resolve().parent)
    main()
