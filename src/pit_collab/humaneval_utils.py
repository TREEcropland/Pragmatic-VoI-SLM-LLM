"""HumanEval (164 Python coding problems) loading, prompt formatting, and Pass@1 grading."""

import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional

SYSTEM_PROMPT_CODE = (
    "You are an expert Python programmer. Complete the given Python function cleanly and accurately. "
    "Return only valid Python code inside a ```python code block."
)


def load_humaneval_items(humaneval_path: Optional[str] = None) -> List[Dict]:
    """Load all 164 HumanEval tasks from a local JSONL file or HuggingFace Hub."""
    if humaneval_path and os.path.exists(humaneval_path):
        rows = [json.loads(line) for line in open(humaneval_path, encoding="utf-8") if line.strip()]
    else:
        from datasets import load_dataset

        ds = load_dataset("openai/openai_humaneval", split="test")
        rows = [dict(ds[i]) for i in range(len(ds))]
    return [
        {
            "idx": i,
            "task_id": r["task_id"],
            "prompt": r["prompt"],
            "test": r["test"],
            "entry_point": r["entry_point"],
        }
        for i, r in enumerate(rows)
    ]


def build_humaneval_prompt_ids(prompt_code: str, tokenizer):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_CODE},
        {
            "role": "user",
            "content": (
                "Complete the following Python function. Keep the exact function signature and imports.\n\n"
                f"```python\n{prompt_code}\n```"
            ),
        },
    ]
    enc = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    return enc.input_ids if hasattr(enc, "input_ids") else enc


def extract_python_code(generated_text: str, prompt_code: str, entry_point: str) -> str:
    """Extract executable Python code from an instruction-tuned model response."""
    text = generated_text.strip()
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        code = blocks[0]
    else:
        code = re.sub(r"^```(?:python)?\s*\n?", "", text, flags=re.IGNORECASE)
        code = code.split("```")[0]

    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        prefix_lines = []
        for ln in prompt_code.splitlines():
            if re.match(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", ln):
                break
            prefix_lines.append(ln)
        prefix = "\n".join(prefix_lines).strip()
        if prefix:
            return prefix + "\n\n" + code + "\n"
        return code + "\n"

    lines = code.splitlines()
    if lines and lines[0].strip() and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln for ln in lines]
    return prompt_code + "\n" + "\n".join(lines) + "\n"


def check_humaneval_pass(
    generated_text: str,
    prompt_code: str,
    test_code: str,
    entry_point: str,
    timeout_s: float = 3.0,
) -> bool:
    """Execute generated code + official HumanEval unit tests in an isolated subprocess."""
    solution = extract_python_code(generated_text, prompt_code, entry_point)
    full_script = (
        "import math, re, sys, typing, itertools, collections, functools, heapq, bisect, string\n"
        "from typing import List, Dict, Tuple, Optional, Any, Set, Union\n\n"
        + solution
        + "\n\n"
        + test_code
        + f"\n\ncheck({entry_point})\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except Exception:
        return False
