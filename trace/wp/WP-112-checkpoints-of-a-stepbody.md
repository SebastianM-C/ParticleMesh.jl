+++
id = "WP-112"
status = "done"
goals = ["A4", "A9"]
depends_on = ["WP-080", "WP-086"]
adds_dependencies = []
+++
# WP-112: checkpoints of a StepBody's state, without walking the loop body

Make `checkpoint_storage` take a `StepBody` loop body and checkpoint the evolved arrays of its one state, in place of the reflective walk over an arbitrary body's fields that WP-080 needed while Checkpointing.jl copied whole bodies, and move the scripts that still checkpoint `@ad_checkpoint`'s closure onto `StepBody`. It works when every checkpoint still continues the run bit for bit in Reference mode, Enzyme's gradient through it still equals the plain reverse pass's, and any other loop body is refused before the first step.

Outcome: T-1112, T-1150, T-1170 and T-1171 pass unchanged in what they check, and T-1450 shows the refusal (also through `@ad_checkpoint` under Enzyme) and that a store copies the arrays and touches nothing of the state. Checkpointing.jl's own `ArrayStorage` would do the device side with the same bits, but each store into it refreshes the slot's kinetic-energy cache (1.5 to 2.8 times the store time on the CPU) and it takes closures silently as whole-state copies, so `checkpoint_storage` keeps one storage for device and host slots.
