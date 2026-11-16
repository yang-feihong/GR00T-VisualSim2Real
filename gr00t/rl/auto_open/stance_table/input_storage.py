"""Portable stance inputs stored as unchanged NPZ/JSON members in one archive."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ARCHIVE = Path(__file__).with_name('inputs.zip')


def read_input(name):
    with ZipFile(ARCHIVE) as archive:
        return archive.read(name)


def load_input(name):
    import numpy as np
    return np.load(BytesIO(read_input(name)), allow_pickle=False)


def publish_inputs(directory):
    """Replace the archive only after all prepared input members are verified."""
    members = sorted(Path(directory).iterdir())
    temporary = ARCHIVE.with_suffix('.tmp.zip')
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
            for path in members:
                archive.write(path, path.name)
        with ZipFile(temporary) as archive:
            for path in members:
                if archive.read(path.name) != path.read_bytes():
                    raise ValueError(f'Input archive verification failed: {path.name}')
        temporary.replace(ARCHIVE)
    finally:
        temporary.unlink(missing_ok=True)
