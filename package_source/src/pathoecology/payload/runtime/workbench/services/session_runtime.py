import threading
from contextlib import contextmanager
from functools import wraps

WORK_LOCK = threading.RLock()
CLOSED_SESSIONS = set()


@contextmanager
def session_work(session_id):
    with WORK_LOCK:
        if session_id and session_id in CLOSED_SESSIONS:
            raise ValueError("This session has ended. Start a new session.")
        yield


def guard_session_work(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with session_work(kwargs.get("session_id")):
            return function(*args, **kwargs)

    return wrapped
