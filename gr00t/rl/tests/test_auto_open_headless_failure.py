"""A failed headless rank must reach its supervisor without renderer teardown."""
import ast
import subprocess
import sys
from pathlib import Path


def test_headless_error_exits_nonzero_without_interpreter_teardown():
    entry = Path(__file__).resolve().parents[1] / 'scripts/doorman_auto_open.py'
    main = next(n for n in ast.parse(entry.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'main')
    handler = next(n for n in ast.walk(main) if isinstance(n, ast.ExceptHandler)
                   and isinstance(n.type, ast.Name) and n.type.id == 'BaseException')
    code = '''import os, sys, traceback, atexit
from types import SimpleNamespace
args = SimpleNamespace(headless=True)
atexit.register(lambda: print("UNSAFE_RENDERER_TEARDOWN"))
'''
    statement = ast.Try(body=[ast.Raise(exc=ast.Call(func=ast.Name(id='RuntimeError', ctx=ast.Load()),
                           args=[ast.Constant(value='camera readback failed')], keywords=[]))],
                        handlers=[handler], orelse=[], finalbody=[])
    code += ast.unparse(ast.fix_missing_locations(statement))
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=10)
    assert result.returncode == 1
    assert 'camera readback failed' in result.stderr
    assert 'UNSAFE_RENDERER_TEARDOWN' not in result.stdout
