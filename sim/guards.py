"""Guards: never write to ~/motor-decoding; keep later recording days blind until E reports (J-0);
keep pilot logs away from the analysis."""
import os
import sys

from . import config

_installed = False


def _under(path, root):
    try:
        p = os.path.realpath(os.fspath(path))
    except TypeError:
        return False
    r = os.path.realpath(root)
    return p == r or p.startswith(r + os.sep)


def _is_write(mode, flags):
    if isinstance(mode, str) and any(c in mode for c in "wax+"):
        return True
    if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC):
        return True
    return False


def _hook(event, args):
    if event == "open" and args:
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if path is not None and _is_write(mode, flags) and _under(path, config.MD_ROOT):
            raise PermissionError(f"write guard: refusing to open {path} for writing (~/motor-decoding is read-only)")
    elif event in ("os.remove", "os.rename", "os.mkdir", "os.rmdir", "shutil.rmtree", "os.replace"):
        for a in args[:2]:
            if isinstance(a, (str, bytes, os.PathLike)) and _under(a, config.MD_ROOT):
                raise PermissionError(f"write guard: refusing {event} on {a} (~/motor-decoding is read-only)")


def install_write_guard():
    """Audit hook (cannot be removed once installed) that blocks writes under ~/motor-decoding."""
    global _installed
    if not _installed:
        sys.dont_write_bytecode = True
        sys.addaudithook(_hook)
        _installed = True


def allowed_days():
    if config.E_REPORTED_COMMIT is None:
        return {config.DAY0}
    return set(config.RECORDING_DAYS)


def check_day(day):
    if day not in config.RECORDING_DAYS:
        raise ValueError(f"day {day} is not one of the recording days {sorted(config.RECORDING_DAYS)}")
    if day not in allowed_days():
        raise PermissionError(f"blind guard (J-0): recording day {day} may not be read until "
                              "E's monkey-M verdicts are committed and E_REPORTED_COMMIT is set")


REFUSED_DIRS = ("pilot", "smoke")       # smoke/: the smoke test (Willa 2026-11-12), never analysed


def check_not_pilot(path):
    """Analysis code may not read pilot/ or smoke/ (any path component)."""
    hit = [d for d in REFUSED_DIRS if d in os.path.normpath(os.fspath(path)).split(os.sep)]
    if hit:
        raise PermissionError(f"{hit[0]} guard: analysis code may not read {path}")
