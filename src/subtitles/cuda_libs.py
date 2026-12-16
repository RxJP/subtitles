"""Make pip-installed CUDA 12 runtime libraries visible to CTranslate2.

CTranslate2 loads cuBLAS and cuDNN dynamically with ``dlopen``. Wheels such as
``nvidia-cublas-cu12`` and ``nvidia-cudnn-cu12`` install the libraries inside
site-packages, which is not on the dynamic loader's search path by default.
Preloading them with ``RTLD_GLOBAL`` lets CTranslate2 find them without
requiring the user to export ``LD_LIBRARY_PATH`` before running.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path

_PRELOADED = False
_RTLD_GLOBAL = getattr(ctypes, "RTLD_GLOBAL", 0)


def _library_dir(module_name: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def _load_library(path: Path) -> None:
    try:
        ctypes.CDLL(str(path), mode=_RTLD_GLOBAL)
    except OSError:
        # The subsequent model load reports a precise error if a required
        # library is still missing. Trying the remaining libraries is harmless.
        pass


def preload_cuda_libraries() -> None:
    """Best-effort preload of pip-installed cuBLAS and cuDNN shared libraries."""
    global _PRELOADED
    if _PRELOADED or os.environ.get("SUBTITLES_DISABLE_CUDA_PRELOAD") == "1":
        return
    _PRELOADED = True

    for module_name in ("nvidia.cublas.lib", "nvidia.cudnn.lib"):
        directory = _library_dir(module_name)
        if directory is None or not directory.is_dir():
            continue
        libraries = sorted(directory.glob("*.so*"))
        if module_name == "nvidia.cudnn.lib":
            # The top-level cuDNN shim loads the feature libraries lazily;
            # load those first, then the shim itself.
            libraries.sort(key=lambda path: path.name == "libcudnn.so.9")
        for library in libraries:
            if library.is_file():
                _load_library(library)
