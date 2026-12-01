+++
id = "WP-114"
status = "done"
goals = ["A4", "A9"]
depends_on = ["WP-080", "WP-086"]
adds_dependencies = []
+++
# WP-114: checkpoints of a StepBody's state, without walking the loop body

Make `checkpoint_storage` take a `StepBody` loop body and checkpoint the evolved arrays of its one state, in place of the reflective walk over an arbitrary body's fields that WP-080 needed while Checkpointing.jl copied whole bodies, and move the scripts that still checkpoint `@ad_checkpoint`'s closure onto `StepBody`. It works when every checkpoint still continues the run bit for bit in Reference mode, Enzyme's gradient through it still equals the plain reverse pass's, and any other loop body is refused before the first step.

Outcome: T-1112, T-1150, T-1170 and T-1171 pass unchanged in what they check, with gradients bit for bit those of the walk's storage, and T-1470 shows the refusal (when Enzyme's reverse pass instantiates the scheme, through `@ad_checkpoint` too) and that a store copies the arrays and touches nothing of the state. Checkpointing.jl's own `ArrayStorage` would do the device side with the same bits, but each store into it refreshes the slot's kinetic-energy cache and it takes closures silently as whole-state copies, so `checkpoint_storage` keeps one storage for device and host slots; host slots are still checked only on the CPU, where they cannot differ from device slots (#554).
