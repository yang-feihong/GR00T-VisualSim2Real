"""Cooperative planning deadlines, scoped to the current request context."""
from contextlib import contextmanager
from contextvars import ContextVar
import time

_deadline = ContextVar('planning_deadline', default=None)


class PlanningBudgetExceeded(RuntimeError):
    pass


def check_planning_budget():
    deadline = _deadline.get()
    if deadline is not None and time.perf_counter() >= deadline:
        raise PlanningBudgetExceeded('planning request budget exhausted')


@contextmanager
def planning_budget(seconds):
    if seconds <= 0:
        raise ValueError('Planning budget must be positive')
    parent = _deadline.get()
    deadline = time.perf_counter() + seconds
    token = _deadline.set(deadline if parent is None else min(parent, deadline))
    try:
        yield
    finally:
        _deadline.reset(token)


@contextmanager
def mandatory_certification():
    """Finish a bounded output certificate even when proposal time is exhausted.

    This cannot launch another search. It preserves already-found batch members
    while unresolved members stop, and never publishes an uncertified proposal.
    """
    token = _deadline.set(None)
    try:
        yield
    finally:
        _deadline.reset(token)
