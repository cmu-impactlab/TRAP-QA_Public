# -*- coding: utf-8 -*-
"""MIG shim for vLLM, loaded via --external_plugins (imported by ms-swift
before the rollout engine is constructed).

Problem: SLURM exposes MIG instances as UUIDs in CUDA_VISIBLE_DEVICES
(e.g. "MIG-bf0156d7-..."), and vLLM's device_id_to_physical_device_id does
int() on that entry -> ValueError. The value feeds NVML lookups (device
capability / name), which are parent-GPU properties; on a node exposing a
single full-card MIG instance, the logical index is the correct physical
index. So: fall back to the logical index when the entry is not an integer.

Defensive by design: if vLLM is absent or the function moved, this prints a
note and does nothing, so the file is harmless outside MIG environments.
"""
import sys



def _patch_vllm_mig():
    try:
        from vllm.platforms import interface as _pi
    except Exception as e:  # vllm missing or refactored: no-op
        print(f"[mig-shim] vllm platforms not patchable ({type(e).__name__}: {e}); skipping", file=sys.stderr)
        return
    target = getattr(_pi.Platform, "device_id_to_physical_device_id", None)
    if target is None:
        print("[mig-shim] device_id_to_physical_device_id not found; vllm layout changed, skipping", file=sys.stderr)
        return

    def patched(device_id):
        try:
            return target(device_id)
        except ValueError:
            # CUDA_VISIBLE_DEVICES entry is a MIG UUID, not an int. NVML
            # capability/name queries are parent-level; on a single-instance
            # node the logical index maps to the right parent.
            print(f"[mig-shim] MIG UUID in CUDA_VISIBLE_DEVICES; using logical index {device_id}", file=sys.stderr)
            return device_id

    _pi.Platform.device_id_to_physical_device_id = staticmethod(patched)
    print("[mig-shim] vLLM device-id mapping patched for MIG UUIDs", file=sys.stderr)


_patch_vllm_mig()


def _fixed_find_loaded_library(lib_name):
    """vLLM upstream fix, backported: match the mapped file's *name prefix*
    ({lib}.so / {lib}-<hash>.so), so unrelated libraries whose names merely
    contain lib_name -- TileLang's libcudart_stub.so being the documented
    case -- cannot hijack the lookup. /proc/self/maps is address-ordered,
    so substring matching is a nondeterministic hijack."""
    with open("/proc/self/maps") as f:
        for line in f:
            start = line.find("/")
            if start == -1:
                continue
            path = line[start:].strip()
            filename = path.rsplit("/", maxsplit=1)[-1]
            if filename.startswith((f"{lib_name}.", f"{lib_name}-")):
                return path
    return None


def _patch_find_loaded_library():
    patched = False
    for modname in ("vllm.utils.system_utils", "vllm.utils"):
        try:
            import importlib
            mod = importlib.import_module(modname)
        except Exception:
            continue
        if getattr(mod, "find_loaded_library", None) is not None:
            mod.find_loaded_library = _fixed_find_loaded_library
            print(f"[mig-shim] {modname}.find_loaded_library patched (prefix match; tilelang stub excluded)", file=sys.stderr)
            patched = True
    if not patched:
        print("[mig-shim] find_loaded_library not found; vllm layout changed or already fixed, skipping", file=sys.stderr)


_patch_find_loaded_library()


def _patch_ctypes_stub_redirect():
    """Layer-zero vaccine: several libraries (vLLM, flashinfer's vendored copy,
    ...) locate libcudart by substring-scanning /proc/self/maps and can pick up
    tilelang's libcudart_stub.so, which lacks real symbols. Module-attribute
    patches cannot cover import-time singletons in every vendor copy, so
    redirect at the chokepoint: any ctypes.CDLL of the stub gets the real
    runtime instead (a strict symbol superset, safe for all callers)."""
    import ctypes
    import ctypes.util
    import glob
    import os
    real = None
    try:
        import nvidia
        for base in nvidia.__path__:
            hits = glob.glob(os.path.join(base, "*", "lib", "libcudart.so*"))
            if hits:
                real = sorted(hits)[-1]
                break
    except Exception:
        pass
    if real is None:
        real = ctypes.util.find_library("cudart")
    if not real:
        print("[mig-shim] real libcudart not found; stub redirect skipped", file=sys.stderr)
        return

    _OrigCDLL = ctypes.CDLL

    class _RedirectingCDLL(_OrigCDLL):
        def __init__(self, name=None, *args, **kwargs):
            try:
                if name and "libcudart_stub" in os.fspath(name):
                    print(f"[mig-shim] redirecting CDLL({name!r}) -> {real}", file=sys.stderr)
                    name = real
            except TypeError:
                pass
            super().__init__(name, *args, **kwargs)

    ctypes.CDLL = _RedirectingCDLL
    print("[mig-shim] ctypes.CDLL stub redirect armed", file=sys.stderr)


_patch_ctypes_stub_redirect()