"""Scene path semantics shared by geometry queries and data recording."""

import re

def is_walkable_ground_path(path):
    """Recognize native scene floors by complete path segment, not leaf mesh name."""
    return ('ground' in path.lower()
            or re.search(r'/(?:floors?(?:_\d+)?|EntrancePorticoFloor)(?:/|$)',path,re.IGNORECASE) is not None)
