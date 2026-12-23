"""Copy stack locations without retaining another thread's live frames.

Live frames retain locals, including native thread-affine TorchScript objects.
Never keep them across a wait, resource query, source lookup or disk write.
"""
import sys


def thread_stack_locations(*, thread_ids=None, limit=None):
    """Return only primitive filename/line/function data, oldest frame first."""
    frames = sys._current_frames()
    frame = None
    try:
        result = {}
        for ident in frames:
            if thread_ids is not None and ident not in thread_ids:
                continue
            frame = frames[ident]
            stack = []
            while frame is not None and (limit is None or len(stack) < limit):
                code = frame.f_code
                stack.append(dict(file=code.co_filename, line=frame.f_lineno,
                                  function=code.co_name))
                frame = frame.f_back
            stack.reverse()
            result[ident] = stack
        return result
    finally:
        # Release while still inside this short, IO-free snapshot, not at the
        # next sampler iteration after the owning thread has left the frame.
        frame = None
        frames.clear()
