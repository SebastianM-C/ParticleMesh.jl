+++
id = "WP-112"
status = "done"
goals = ["A4", "A9"]
depends_on = ["WP-080", "WP-086"]
adds_dependencies = []
+++
# WP-112: checkpoints of a StepBody's state, without walking the loop body

Make `checkpoint_storage` take a `StepBody` loop body and checkpoint the evolved arrays of its one state, in place of the reflective walk over an arbitrary body's fields that WP-080 needed while Checkpointing.jl copied whole bodies, and move the scripts that still checkpoint `@ad_checkpoint`'s closure onto `StepBody`. It works when every checkpoint still continues the run bit for bit in Reference mode, Enzyme's gradient through it still equals the plain reverse pass's, and any other loop body is refused before the first step.
