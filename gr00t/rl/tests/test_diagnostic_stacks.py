"""Passive stack samples must not extend native thread-local lifetimes."""
from types import SimpleNamespace as NS
import weakref

from gr00t.rl import diagnostic_stacks as ds


def test_stack_snapshot_releases_all_frames_before_return(monkeypatch):
    references = []
    class Frame:
        def __init__(self, name, back=None):
            self.f_code = NS(co_filename='unreadable.py', co_name=name)
            self.f_lineno = 7
            self.f_back = back
            references.append(weakref.ref(self))
    def current():
        return {1: Frame('inner', Frame('outer')), 2: Frame('other')}
    monkeypatch.setattr(ds.sys, '_current_frames', current)
    result = ds.thread_stack_locations(thread_ids={1}, limit=2)
    assert result == {1: [dict(file='unreadable.py', line=7, function='outer'),
                          dict(file='unreadable.py', line=7, function='inner')]}
    assert all(reference() is None for reference in references)


def test_real_stack_locations_need_no_source_read(monkeypatch):
    import linecache
    import threading
    def forbidden(*args, **kwargs):
        raise AssertionError('stack sampling must not read source or frame locals')
    monkeypatch.setattr(linecache, 'getline', forbidden)
    ident = threading.get_ident()
    result = ds.thread_stack_locations(thread_ids={ident}, limit=1)
    assert result[ident][-1]['function'] == 'thread_stack_locations'
    assert isinstance(result[ident][-1]['line'], int)
