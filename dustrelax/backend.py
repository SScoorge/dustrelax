"""Zero-pain runtime builder and ctypes loader for the optional C++/OpenMP/CUDA acceleration library.

Key design guarantees for end users:
  1. `pip install .` NEVER fails even on machines without `g++` or `nvcc`!
  2. On first call, automatically compiles the native shared library into a host-specific cache
     (avoiding glibc/ABI clashes on shared HPC filesystems!) if `nvcc` or `g++`/`clang++` is found.
  3. If no C++ compiler is present, seamlessly falls back to the pure `numpy + scipy` backend.
"""

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
from typing import Optional
import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "native" / "dustrelax_kernels.cpp"
_LOADED_LIBS: dict[str, Optional[ctypes.CDLL]] = {}


def _host_abi_tag() -> str:
    """OS/arch/libc ABI tag so shared NFS/SSHFS directories never mix incompatible .so binaries,
    while login and compute nodes sharing the same OS image reuse the same compiled library.
    """
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    libc_ver = "_".join(platform.libc_ver()).strip("_") or "generic"
    src_hash = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:10]
    return f"{sys_name}_{mach}_{libc_ver}_{src_hash}"


def _cache_dir() -> Path:
    base = os.environ.get("DUSTRELAX_CACHE_DIR")
    if base:
        p = Path(base)
    else:
        p = Path.home() / ".cache" / "dustrelax"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _bind_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_i32 = ctypes.c_int32
    c_f64 = ctypes.c_double
    p_i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    p_f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    p_f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    p_void = ctypes.c_void_p  # allows nullptr for optional arrays

    lib.dustrelax_has_cuda.argtypes = []
    lib.dustrelax_has_cuda.restype = c_i32

    lib.dustrelax_solve_targets.argtypes = [
        c_i32, c_i32, c_i32, c_f64, c_f64, c_f64, c_i32, c_i32, c_i32,
        p_f64, p_f64, p_i32, p_i32, p_f64, p_i32,
        p_i32, p_f64, p_f64, p_f64,
        p_i32, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, p_f64, p_i32, p_f64, p_f64, p_i32,
    ]
    lib.dustrelax_solve_targets.restype = c_i32

    lib.dustrelax_eval_step_rates.argtypes = [
        c_i32, c_i32, c_i32, c_f64, c_f64, c_f64, c_i32, c_i32, c_i32,
        p_f64, p_f64, p_i32, p_i32, p_f64, p_i32,
        p_i32, p_f64, p_f64, p_f64,
        p_i32, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_void, p_f64, p_void, p_f64, p_f64,
    ]
    lib.dustrelax_eval_step_rates.restype = c_i32

    lib.dustrelax_solve_transport_bicgstab.argtypes = [
        c_i32, c_i32, c_i32, c_i32, c_f64, c_i32,
        p_i32, p_i32, p_i32,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_i32,
    ]
    lib.dustrelax_solve_transport_bicgstab.restype = c_i32

    lib.dustrelax_precompute_pairs.argtypes = [
        c_i32, c_i32, c_i32, c_f64, c_f64, c_f64, c_i32, c_i32,
        p_f64, p_f64, p_i32, p_i32, p_f64, p_i32,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64,
    ]
    lib.dustrelax_precompute_pairs.restype = c_i32

    lib.dustrelax_eval_cached_rates.argtypes = [
        c_i32, c_i32, c_i32, c_i32,
        p_f64, p_i32, p_i32,
        p_i32, p_f64, p_f64, p_f64,
        p_i32, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, p_f64, p_f64,
    ]
    lib.dustrelax_eval_cached_rates.restype = c_i32

    lib.dustrelax_solve_relaxation_loop.argtypes = [
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_f64, c_f64, c_f64, c_f64,
        c_i32, c_f64, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        p_f64, p_i32, p_i32,
        p_i32, p_f64, p_f64, p_f64,
        p_i32, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64,
        p_i32, p_i32, p_i32,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_i32, p_i32, p_i32,
    ]
    lib.dustrelax_solve_relaxation_loop.restype = c_i32
    return lib


def get_native_lib(prefer_cuda: bool = True, verbose: bool = False) -> tuple[Optional[ctypes.CDLL], str]:
    """Return `(lib, backend_name)` where `backend_name` is `'cuda'`, `'openmp'`, or `'numpy'`."""
    key = "cuda" if prefer_cuda else "omp"
    if key in _LOADED_LIBS and _LOADED_LIBS[key] is not None:
        lib = _LOADED_LIBS[key]
        has_gpu = bool(lib.dustrelax_has_cuda()) if prefer_cuda else False
        return lib, ("cuda" if has_gpu else "openmp")

    tag = _host_abi_tag()
    cdir = _cache_dir()
    ext = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")

    # 1. Try CUDA build if requested and nvcc is on PATH
    if prefer_cuda:
        nvcc = shutil.which("nvcc")
        if nvcc:
            so_cuda = cdir / f"libdustrelax_cuda_{tag}{ext}"
            if not so_cuda.exists():
                cmd = [
                    nvcc, "-O3", "-std=c++17",
                    "-gencode=arch=compute_70,code=sm_70",
                    "-gencode=arch=compute_80,code=sm_80",
                    "-gencode=arch=compute_86,code=sm_86",
                    "-gencode=arch=compute_89,code=compute_89",
                    "-Xcompiler", "-fopenmp -fPIC",
                    "--shared", "-x", "cu",
                    str(_SRC), "-o", str(so_cuda),
                ]
                try:
                    if verbose:
                        print(f"[dustrelax] Compiling CUDA + OpenMP kernel -> {so_cuda.name}", flush=True)
                    subprocess.run(cmd, check=True, capture_output=True, text=True)
                except Exception as exc:
                    if verbose:
                        print(f"[dustrelax] nvcc build skipped ({exc}); trying C++ OpenMP.", flush=True)
            if so_cuda.exists():
                try:
                    lib = _bind_signatures(ctypes.CDLL(str(so_cuda)))
                    _LOADED_LIBS["cuda"] = lib
                    _LOADED_LIBS["omp"] = lib
                    return lib, ("cuda" if lib.dustrelax_has_cuda() else "openmp")
                except Exception:
                    pass

    # 2. Try C++17 OpenMP build (g++ / clang++ / c++)
    if "omp" in _LOADED_LIBS and _LOADED_LIBS["omp"] is not None:
        return _LOADED_LIBS["omp"], "openmp"

    so_omp = cdir / f"libdustrelax_omp_{tag}{ext}"
    if not so_omp.exists():
        cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if cxx:
            omp_flags = ["-O3", "-std=c++17", "-shared", "-fPIC"]
            if platform.system() != "Darwin":
                omp_flags.extend(["-march=native", "-fopenmp"])
            cmd = [cxx, *omp_flags, str(_SRC), "-o", str(so_omp)]
            try:
                if verbose:
                    print(f"[dustrelax] Compiling OpenMP CPU kernel -> {so_omp.name}", flush=True)
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except Exception:
                # Retry without -fopenmp / -march=native for minimal compilers (e.g. Apple Clang without libomp)
                cmd_min = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", str(_SRC), "-o", str(so_omp)]
                try:
                    subprocess.run(cmd_min, check=True, capture_output=True, text=True)
                except Exception:
                    pass

    if so_omp.exists():
        try:
            lib = _bind_signatures(ctypes.CDLL(str(so_omp)))
            _LOADED_LIBS["omp"] = lib
            return lib, "openmp"
        except Exception:
            pass

    return None, "numpy"
