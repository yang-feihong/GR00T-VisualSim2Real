"""Task exclusions use measured semantics, independent of asset identifiers."""
from gr00t.rl.vlnverse_doors.task_scope import task_exclusion


def test_exclusion_uses_only_measured_handle_category_and_sidedness():
    assert task_exclusion({'asset_id':'arbitrary:one','unresolved_handle_review':{'category':'vertical_hardware_no_horizontal_press_lever'}})=='fixed_vertical_pull_handle'
    assert task_exclusion({'asset_id':'arbitrary:two','handle_geometry_proposal':{'has_bilateral_handles':False}})=='single_sided_handle'
    assert task_exclusion({'asset_id':'kujiale_0013:1f48471cd678','handle_geometry_proposal':{'has_bilateral_handles':True}}) is None
    assert task_exclusion({'status':'handle_geometry_unresolved'}) is None
