"""Atomic task-agnostic stage progress reporting."""

def write_progress_text(output_dir, text):
    path = output_dir / "progress.txt"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_stage_progress(output_dir, stage_enum, fsm, episode_step, elapsed_s):
    stages = fsm.stage.detach().cpu().numpy()
    stage_steps = fsm.stage_steps.detach().cpu().numpy()
    lines = [f"episode_step={episode_step} elapsed_s={elapsed_s:.1f}"]
    for value in sorted(set(int(item) for item in stages)):
        mask = stages == value
        name = stage_enum(value).name
        steps = stage_steps[mask]
        limit = int(fsm.stage_limits[value].item())
        budget = "terminal" if limit <= 0 else str(limit)
        lines.append(
            f"stage={name} count={int(mask.sum())} "
            f"stage_steps={int(steps.min())}-{int(steps.max())}/{budget}"
        )
    write_progress_text(output_dir, "\n".join(lines) + "\n")
    return fsm.stage.detach().clone()
