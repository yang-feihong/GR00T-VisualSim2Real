"""Offline task exclusions from measured handle type and sidedness."""


def task_exclusion(result):
    if result.get('unresolved_handle_review', {}).get('category') == 'vertical_hardware_no_horizontal_press_lever':
        return 'fixed_vertical_pull_handle'
    if result.get('handle_geometry_proposal', {}).get('has_bilateral_handles') is False:
        return 'single_sided_handle'
    return None
