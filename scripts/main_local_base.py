"""
Importable shim for `main-local.py` (hyphenated name is not importable).

Multiprocessing spawn requires callables from importable modules; this exec's
`main-local.py` into this module's namespace after fixing sys.path.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
del _p

_MAIN_LOCAL_PATH = os.path.join(_HERE, "main-local.py")

with open(_MAIN_LOCAL_PATH, "r", encoding="utf-8") as _f:
    _code = _f.read()

exec(compile(_code, _MAIN_LOCAL_PATH, "exec"), globals(), globals())
