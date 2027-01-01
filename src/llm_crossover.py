import os
import sys
import argparse
import random

# Ensure repo root is on sys.path so `src` imports work from generated bash scripts
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src import llm_utils
from src.cfg.constants import *
from src.utils.print_utils import box_print


def augment_network(input_filename_x, input_filename_y, output_filename,
                    top_p=0.15, llm_model=LLM_QWEN, temperature=0.1, apply_quality_control=False):
    """Generate a child by replacing one option in parent X.

    Compare matching positions in random order, using the first differing
    pair or the last pair inspected if all match. Preserve X's prefix and
    the selected option's note. An empty response falls back to the prompt.

    Parameters
    ----------
    input_filename_x : str or os.PathLike
        Parent module that supplies the child's structure and unchanged options.
    input_filename_y : str or os.PathLike
        Second parent supplying the paired option and any prompt history.
    output_filename : str or os.PathLike
        Child module to create or overwrite in an existing directory.
    top_p : float, optional
        Cumulative probability cutoff for nucleus sampling. Defaults to 0.15.
    llm_model : str, optional
        Model identifier used to select the generation client. Defaults to ``LLM_QWEN``.
    temperature : float, optional
        Sampling temperature passed to the client. Defaults to 0.1.
    apply_quality_control : bool, optional
        Request the experimental check against the corresponding seed option.
        Disabled by default.

    Returns
    -------
    None
        Writes the child to disk.

    Raises
    ------
    ValueError
        If either parent lacks a ``# --OPTION--`` marker.
    """
    # Split the input files
    parts_x = llm_utils.split_file(input_filename_x)
    parts_y = llm_utils.split_file(input_filename_y)
    # Create tuples of parts to be augmented
    parts = [(x, y, idx) for idx, (x, y) in enumerate(zip(parts_x[1:], parts_y[1:]))]
    if not parts:
        raise ValueError("Both parents need at least one # --OPTION-- marker")
    random.shuffle(parts)
    # Find differing parts
    for x, y, augment_idx in parts:
        if x.strip() != y.strip():
            break

    # Select a template file
    template_fname = random.choice(['crossover.txt', 'crossover_s.txt'])
    template_path = f'{ROOT_DIR}/templates/CrossOver/{template_fname}'
    with open(template_path, 'r') as file:
        template_txt = file.read()

    # Add code to be augmented
    txt2llm = template_txt.format(x.strip(), y.strip())
    # Generate augmented code
    code_from_llm = llm_utils.generate_augmented_code(txt2llm, augment_idx, apply_quality_control,
                                            top_p, llm_model, temperature)
    
    if not code_from_llm:
        code_from_llm = txt2llm
    
    # The split array also contains the fixed prefix at index zero.
    note_txt = llm_utils.extract_note(x)
    parts_x[augment_idx + 1] = f"\n{note_txt}{code_from_llm}\n"
    # Prepare and write the augmented code to output file
    write_augmented_code(output_filename, parts_x, parts_y)
    box_print(f"Python code saved to {os.path.basename(output_filename)}", print_bbox_len=120, new_line_end=False)
    print('Job done')


def write_augmented_code(output_filename, parts_x, parts_y):
    """Write the child module, including any prompt history from parent Y.

    Parameters
    ----------
    output_filename : str or os.PathLike
        Destination file to create or overwrite.
    parts_x : list of str
        Fixed prefix followed by the child's options, including the replacement.
        The writer rejoins them with ``# --OPTION--`` markers.
    parts_y : list of str
        Second parent's split source. Only text before the ``# --PROMPT LOG--``
        marker in its prefix contributes to the child's history.

    Returns
    -------
    None
        Writes the assembled source to the destination.
    """
    history, marker, _ = parts_y[0].partition("# --PROMPT LOG--\n")
    prompt_log_cross = ""
    if marker and history.strip():
        prompt_log_cross = f"\n# {'='*10} Start: GeneCrossed\n{history.strip()}\n# {'='*10} End:\n"

    python_network_txt = prompt_log_cross + '# --OPTION--'.join(parts_x)

    with open(output_filename, 'w') as file:
        file.write(python_network_txt)


if __name__ == "__main__":
    # Create the parser
    parser = argparse.ArgumentParser(description='Augment Python Network Script.')

    # Add arguments
    parser.add_argument('input_filename_x', type=str, help='Input file name')
    parser.add_argument('input_filename_y', type=str, help='Input file name')
    parser.add_argument('output_filename', type=str, help='Output file name')
    parser.add_argument('--llm_model', type=str, default=False, help='LLM Model Name')
    parser.add_argument('--top_p', type=float, default=0.15, help='Top P value for text generation')
    parser.add_argument('--temperature', type=float, default=0.1, help='Temperature value for text generation')
    parser.add_argument('--apply_quality_control', type=llm_utils.str2bool, default=False, help='Use LLM QC')

    # Parse the arguments
    args = parser.parse_args()

    # Call the function with the parsed arguments
    augment_network(input_filename_x=args.input_filename_x,
                    input_filename_y=args.input_filename_y,
                    output_filename=args.output_filename,
                    top_p=args.top_p, 
                    llm_model=args.llm_model,
                    temperature=args.temperature,
                    apply_quality_control=args.apply_quality_control,
                   )
