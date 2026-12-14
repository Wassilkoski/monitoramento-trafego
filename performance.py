"""Small platform helpers for keeping the preview responsive under inference."""

import ctypes
import os


def set_current_thread_priority(priority):
    """Set the current Windows thread's scheduling priority when available."""
    if os.name != "nt":
        return False
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentThread.restype = ctypes.c_void_p
        kernel32.SetThreadPriority.argtypes = (ctypes.c_void_p, ctypes.c_int)
        kernel32.SetThreadPriority.restype = ctypes.c_int
        return bool(kernel32.SetThreadPriority(kernel32.GetCurrentThread(), int(priority)))
    except (AttributeError, OSError):
        return False
