"""Disk-space guard and atomic writes for long training runs (pure standard library).

Why: on 15 Nov 2026 the shared VM disk was full (0 bytes available) and a job that fails while writing
a checkpoint hours into a run loses the run. Two protections:

  require_free(path, need_bytes, what)  abort BEFORE the run starts if the free space is too small
  atomic(path, writer)                  write to path.tmp, then rename; a failed write never leaves a
                                        truncated file under the final name and never destroys the
                                        previous good copy

shutil.disk_usage reports the space available to the current (non-root) user.
"""
import os
import shutil
import sys


def free_bytes(path):
    path = os.path.abspath(path)
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return shutil.disk_usage(path).free


def require_free(path, need_bytes, what='', exit_code=4):
    free = free_bytes(path)
    gib = 2 ** 30
    if free < need_bytes:
        sys.stderr.write(
            f'DISK GUARD: need about {need_bytes / gib:.2f} GiB free under {path} ({what}), '
            f'only {free / gib:.2f} GiB available. Nothing was started. Free space first '
            f'(repro/tools/prune_at_ckpts.sh lists what can go).\n')
        sys.exit(exit_code)
    return free


def atomic(path, writer):
    """writer(tmp_path) must write the complete file; it is renamed to path only if it returned."""
    tmp = path + '.tmp'
    try:
        writer(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
