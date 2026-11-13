"""Run environment for the latency gate and every session (pre-registered 2026-11-12, decision log
175ae62; environment fixes only, no criterion change).

prepare(reason) is called once at the start of the gate, `runner session` and `runner practice`:
  - App Nap off: an NSProcessInfo activity (NSActivityUserInitiated | NSActivityLatencyCritical)
    held for the life of the process, declared through the Objective-C runtime (ctypes; no new
    dependency);
  - `caffeinate -dimsu -w <own pid>`, started by the process itself (a child, so the quiet check
    counts it as the simulator's own tree), ends with the process;
  - a WARNING (recorded, not a refusal) if the Claude desktop app is running: it auto-updated and
    relaunched itself frontmost during gate run 3 (decision log). Quit it and turn on Do Not
    Disturb / Focus before the gate and every session.
The returned dict is stored in the output (gate JSON, session.json, practice.json).
"""
import ctypes
import ctypes.util
import os
import subprocess
import sys

NS_ACTIVITY_USER_INITIATED = 0x00FFFFFF
NS_ACTIVITY_LATENCY_CRITICAL = 0xFF00000000
ACTIVITY_OPTIONS = NS_ACTIVITY_USER_INITIATED | NS_ACTIVITY_LATENCY_CRITICAL
CAFFEINATE_ARGS = ["caffeinate", "-dimsu"]
CLAUDE_APP = "/Applications/Claude.app/Contents/MacOS/Claude"

_held = {"token": None, "caffeinate": None}


def _msg(restype, *argtypes):
    """objc_msgSend cast to one prototype (it must not be called as a variadic function on arm64)."""
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    return ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(addr)


def begin_activity(reason, options=ACTIVITY_OPTIONS):
    """Hold an NSProcessInfo activity for the rest of the process's life. Returns True on success."""
    if sys.platform != "darwin":
        return False
    if _held["token"]:
        return True
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    sel = objc.sel_registerName
    text = _msg(ctypes.c_void_p, ctypes.c_char_p)(objc.objc_getClass(b"NSString"), sel(b"stringWithUTF8String:"),
                                                  reason.encode())
    info = _msg(ctypes.c_void_p)(objc.objc_getClass(b"NSProcessInfo"), sel(b"processInfo"))
    token = _msg(ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p)(info, sel(b"beginActivityWithOptions:reason:"),
                                                                    options, text)
    if not token:
        return False
    _msg(ctypes.c_void_p)(token, sel(b"retain"))          # keep it alive; never ended (process lifetime)
    _held["token"] = token
    return True


def start_caffeinate():
    """caffeinate -dimsu watching this process; returns its PID (None if unavailable)."""
    if _held["caffeinate"] is not None:
        return _held["caffeinate"].pid
    try:
        p = subprocess.Popen(CAFFEINATE_ARGS + ["-w", str(os.getpid())], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        return None
    _held["caffeinate"] = p
    return p.pid


def claude_app_running(ps_output=None):
    """PIDs of the Claude desktop app's main process (read-only `ps`)."""
    if ps_output is None:
        ps_output = subprocess.run(["ps", "-Ao", "pid=,comm="], capture_output=True, text=True).stdout
    out = []
    for line in ps_output.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1] == CLAUDE_APP:
            out.append(int(parts[0]))
    return out


def prepare(reason, log=print):
    rec = {"app_nap_activity": begin_activity(reason), "activity_options": hex(ACTIVITY_OPTIONS),
           "caffeinate_args": CAFFEINATE_ARGS + ["-w", "<own pid>"], "caffeinate_pid": start_caffeinate(),
           "claude_app_pids": claude_app_running()}
    rec["warnings"] = []
    if rec["claude_app_pids"]:
        rec["warnings"].append("the Claude desktop app is running: quit it and turn on Do Not Disturb/Focus "
                               "(it relaunched itself frontmost during gate run 3)")
    if not rec["app_nap_activity"]:
        rec["warnings"].append("App Nap activity could not be declared")
    for w in rec["warnings"]:
        log(f"WARNING: {w}")
    return rec
