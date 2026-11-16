"""Lossless result archive with independent temporary files for parallel builders."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / 'results.zip'
PENDING = HERE / '.results_pending'


def result_exists(name):
    if (PENDING / name).is_file():
        return True
    if not ARCHIVE.exists():
        return False
    with ZipFile(ARCHIVE) as archive:
        return name in archive.namelist()


def read_result(name):
    """Read an original member unchanged; pending rebuilds take precedence."""
    path = PENDING / name
    if path.is_file():
        return path.read_bytes()
    with ZipFile(ARCHIVE) as archive:
        return archive.read(name)


def load_result(name):
    import numpy as np
    return np.load(BytesIO(read_result(name)), allow_pickle=False)


def publish_results():
    """Atomically archive completed pending files after all workers have exited."""
    pending = {p.relative_to(PENDING).as_posix(): p for p in PENDING.rglob('*') if p.is_file()}
    if any('.tmp.' in name for name in pending):
        raise ValueError('Unfinished result files cannot be published')
    if not pending:
        return
    temporary = ARCHIVE.with_suffix('.tmp.zip')
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as target:
        if ARCHIVE.exists():
            with ZipFile(ARCHIVE) as source:
                for member in source.infolist():
                    if member.filename not in pending:
                        target.writestr(member, source.read(member))
        for name, path in sorted(pending.items()):
            target.write(path, name)
    with ZipFile(temporary) as target:
        for name, path in pending.items():
            if target.read(name) != path.read_bytes():
                raise ValueError(f'Archive verification failed: {name}')
    temporary.replace(ARCHIVE)
    for path in pending.values():
        path.unlink()
    for path in sorted(PENDING.rglob('*'), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir():
            path.rmdir()
    PENDING.rmdir()
