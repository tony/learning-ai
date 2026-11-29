"""Keep pytest from importing lessons whose dependencies the project environment lacks.

The project environment contains NumPy. The PyTorch lesson installs the CPU
build from its PEP 723 header. Run it with ``uv run --script``.
"""

import importlib.util

collect_ignore_glob: list[str] = []
if importlib.util.find_spec("torch") is None:
    collect_ignore_glob.append("053_earn_pytorch.py")
