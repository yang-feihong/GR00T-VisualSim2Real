"""Keep completed recordings separate from resources that prevent scene reuse."""


class SceneRetirementRequired(RuntimeError):
    """The completed batch is publishable, but its process must be retired."""


def retire_after_completed_batch(args, errors):
    if (not errors or not getattr(args, '_persistent_scene', False)
            or not all(isinstance(error, SceneRetirementRequired) for error in errors)):
        return False
    args._persistent_retire_reasons = [str(error) for error in errors]
    return True
