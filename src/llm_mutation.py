import os
import sys
import numpy as np
import argparse
from pathlib import Path

# Ensure repo root is on sys.path so `src` imports work even when launched from nested dirs
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src import llm_utils
from src.cfg.constants import *
from src.utils.print_utils import box_print


def validate_generated_chunk(code_from_llm):
    """Check a generated option against the configured forbidden patterns.

    Parameters
    ----------
    code_from_llm : str
        Generated source to search for forbidden substrings.

    Returns
    -------
    bool
        True if no pattern matches or no pattern list is configured.
    str
        Reason for the first rejection, or an empty string on success.
    """
    try:
        for pattern, reason in FORBIDDEN_PATTERNS:
            if pattern in code_from_llm:
                return False, reason
        return True, ""
    except NameError:
        return True, ""

def augment_network(input_filename='network.py', output_filename='network_x.py', template_txt=None,
                    top_p=0.15, llm_model=LLM_DEEPSEEK, temperature=0.1, apply_quality_control=False):
    """Replace one randomly selected option while preserving the fixed prefix.

    A nonempty response that fails chunk validation falls back to the
    parent option. An empty response currently falls back to the prompt.

    Parameters
    ----------
    input_filename : str or os.PathLike, optional
        Parent module with at least one ``# --OPTION--`` marker.
        Defaults to ``network.py``.
    output_filename : str or os.PathLike, optional
        Variant to create or overwrite. Defaults to ``network_x.py``.
    template_txt : str or os.PathLike
        Path to the prompt file, absolute or relative to ``ROOT_DIR``.
        Supply a path even though the signature defaults to ``None``.
        The first literal ``{}`` receives the selected code.
    top_p : float, optional
        Cumulative probability cutoff for nucleus sampling. Defaults to 0.15.
    llm_model : str, optional
        Model identifier used to select the generation client. Defaults to ``LLM_DEEPSEEK``.
    temperature : float, optional
        Sampling temperature passed to the client. Defaults to 0.1.
    apply_quality_control : bool, optional
        Request the experimental check against the corresponding seed option.
        Disabled by default.

    Returns
    -------
    None
        Creates missing parent directories and writes the variant.

    Raises
    ------
    ValueError
        If the parent has no editable option or the template lacks ``{}``.
    """
    print(f'Loading {input_filename} code')
    print('Using')
    parts = llm_utils.split_file(input_filename)
    augment_idx = np.random.randint(1, len(parts))
    # select code to be augmented randomly 
    code2llm = parts[augment_idx]
    fname = os.path.join(ROOT_DIR, template_txt)
    with open(fname, 'r') as file:
        template_txt = file.read()
    
    # Prompt templates use a single literal "{}" marker for the code chunk.
    # Using str.format would treat JSON/dict examples in the prompt as fields.
    if "{}" not in template_txt:
        raise ValueError(f"Prompt template {fname} must contain a literal {{}} code placeholder")
    txt2llm = template_txt.replace("{}", code2llm.strip(), 1)
    code_from_llm = llm_utils.generate_augmented_code(txt2llm, augment_idx-1, apply_quality_control,
                                            top_p, llm_model, temperature)
    
    if not code_from_llm:
        code_from_llm = txt2llm
    else:
        valid_code, invalid_reason = validate_generated_chunk(code_from_llm)
        if not valid_code:
            print(f"Rejected generated chunk: {invalid_reason}. Falling back to parent chunk.", flush=True)
            code_from_llm = code2llm.strip()

    note_txt = llm_utils.extract_note(code2llm)
    parts[augment_idx] = f"\n{note_txt}{code_from_llm}\n"
    python_network_txt = '# --OPTION--'.join(parts)
    # Write the text to the file
    output_file = Path(output_filename)
    output_file.parent.mkdir(exist_ok=True, parents=True)
    output_file.write_text(python_network_txt)

        
    box_print(f"Python code saved to {os.path.basename(output_filename)}", print_bbox_len=120, new_line_end=False)
    print('Job Done')


    
if __name__ == "__main__":
    # Create the parser
    parser = argparse.ArgumentParser(description='Augment Python Network Script.')

    # Add arguments
    parser.add_argument('input_filename', type=str, help='Input file name')
    parser.add_argument('output_filename', type=str, help='Output file name')
    parser.add_argument('template_txt', type=str, help='Template txt')
    parser.add_argument('--llm_model', type=str, default=False, help='LLM Model Name')
    parser.add_argument('--top_p', type=float, default=0.15, help='Top P value for text generation')
    parser.add_argument('--temperature', type=float, default=0.1, help='Temperature value for text generation')
    parser.add_argument('--apply_quality_control', type=llm_utils.str2bool, default=False, help='Use LLM QC')

    # Parse the arguments
    args = parser.parse_args()
    

    # Call the function with the parsed arguments
    augment_network(input_filename=args.input_filename,
                    output_filename=args.output_filename,
                    template_txt=args.template_txt,
                    llm_model=args.llm_model,
                    top_p=args.top_p, 
                    temperature=args.temperature,
                    apply_quality_control=args.apply_quality_control,
                   )
