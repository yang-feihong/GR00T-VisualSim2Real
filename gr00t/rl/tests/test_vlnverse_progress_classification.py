"""An aborted neighbouring probe must not be called a lever failure."""
from gr00t.rl.scripts.summarize_vlnverse_reference_progress import classify
from gr00t.rl.vlnverse_doors.probe_validity import REFERENCE_PROTOCOL_VERSION


def interrupted():
    return dict(reference_protocol_version=REFERENCE_PROTOCOL_VERSION,
                fixed_base_verified=True, checks=dict(finite=True,
                    joint_excursions_numerically_valid=True,complete_probe=False,
                    handle_reaches_thirty_degrees=False))


def test_unpressed_handle_in_aborted_batch_is_pending():
    assert classify(interrupted())=='interrupted_probe_awaiting_retest'


def test_own_numerical_error_is_not_hidden_as_pending_neighbour():
    result=interrupted();result['checks']['finite']=False
    assert classify(result)=='numerical_error_needs_repair'


def test_completed_probe_can_report_a_real_handle_response_failure():
    result=interrupted();result['checks']['complete_probe']=True
    assert classify(result)=='handle_or_latch_response_needs_review'
