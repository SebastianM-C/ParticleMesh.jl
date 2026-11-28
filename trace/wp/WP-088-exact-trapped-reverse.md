+++
id = "WP-088"
status = "done"
goals = ["A0", "A7", "A8"]
depends_on = ["WP-078", "WP-080", "WP-083"]
+++
# WP-088: the trapped-beam step's reverse pass without its open disagreements

Find and remove the causes of the three disagreements left in Enzyme's reverse pass through the trapped-beam step on CUDA: the drift of the checkpointed gradient once a reversed segment holds more than 20 steps (#548), the window refill's `sum!` that frees its flags array and keeps the flag-sum workaround in place (#565), and the per-piece dot-product mismatches of the births and `current!` (#566). It works when each piece's dot-product test and the whole run's reverse gradient at 40 steps per segment agree with forward-mode duals to roundoff, without the flag-sum workaround. Outcome: `reports/wp-088-exact-trapped-reverse.md` and the probes in `scripts/enzyme/probes/`; none of the three was in Enzyme's reverse pass on today's code: the drift does not reproduce since WP-080's one-step reversal, #576 had already replaced the flag sums, `current!`'s mismatch came from checking it at the step's start, and the births' came from ForwardDiff taking `Dual(0, ẇ) > 0` as true, which gives the Dual run births the Float32 run does not have (#604), while Dual{4} sits 10⁻³ from Dual{1} and the reverse in the waist and density.
