+++
id = "WP-101"
status = "active"
goals = ["A1", "A2", "A3", "A5", "A7"]
depends_on = ["WP-063", "WP-065", "WP-067", "WP-092", "WP-094"]
adds_dependencies = []
+++
# WP-101: the ionization rate law and the particles' gather chosen in the case file, and what they do to the trapped beam

An LWFA case names its dopant's rate law (the tunnelling rate with FBPIC's conventions, or Tong and Lin's barrier-suppressed rate with the conventions its α were fitted with) and its particles' gather, with the gather compensated for the shape's loss of laser field by default, and the trapped-beam case of WP-065 takes the law that best matches the published MCTDHF rates of N⁵⁺ over the fields its atoms see. It holds when a case without the new keys builds the problem it built before and the numerics with the gather compensated, each law's rate in a vacuum pulse of the case's peak field is held against the MCTDHF reference, and J and its gradient at λ₀/16 to λ₀/64 are reported for each law with each gather.
Left: the work is on branch `claude/project-thread-fmcr4c`.
