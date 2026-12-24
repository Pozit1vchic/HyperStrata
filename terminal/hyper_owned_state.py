"""Private per-user state and non-blocking launch lease."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import stat


def private_dir(path: Path) -> Path:
    from strata_control.private_files import private_mkdir, is_private, restrict_to_current_user, volume_has_acls
    private_mkdir(path, parents=True)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"HyperStrata state directory is not an ordinary directory: {path}")
    if not volume_has_acls(path):
        raise ValueError("HyperStrata's private runtime state needs a local filesystem with file permissions")
    if not is_private(path):
        restrict_to_current_user(path, directory=True)
    if not is_private(path):
        raise ValueError(f"could not protect HyperStrata state directory: {path}")
    return path


@contextlib.contextmanager
def owner_lease(path: Path):
    """Do not wait or signal any other process. OS releases the lock on exit."""
    from strata_control.private_files import is_private, restrict_to_current_user
    private_dir(path.parent)
    if path.is_symlink():
        raise ValueError("HyperStrata state lock is not an ordinary file")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    acquired = False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("HyperStrata state lock is not an ordinary file")
        if not is_private(path):
            restrict_to_current_user(path, directory=False)
        if os.name == "nt":
            from strata_control import winproc
            acquired = winproc.try_lock(fd, exclusive=True)
        else:
            import fcntl
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except BlockingIOError:
                acquired = False
        if not acquired:
            raise ValueError("another HyperStrata process owns the launch lease; stop it first (or explicitly use --allow-concurrent for serve/run)")
        yield
    finally:
        try:
            if acquired:
                if os.name == "nt":
                    winproc.unlock(fd)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
