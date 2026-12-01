+++
id = "WP-107"
status = "done"
goals = ["A0", "A3", "A6", "A7"]
depends_on = ["WP-098", "WP-091"]
+++
# WP-107: Enzyme's reverse rule for kernels from a KernelAbstractions fork, with the tape stored by columns

Take KernelAbstractions in `scripts/` from a fork whose Enzyme extension carries WP-098's reverse rule (Active and MixedDuplicated kernel arguments, every argument overwritten) instead of patching the extension at run time; store each thread's Enzyme tape by 32-bit words, word by word across threads, so that a warp's tape stores and loads coalesce (WP-091 measured 5.3 times the needed L2 store sectors in the 3D push's augmented forward); and on a GPU wait for the device only where the host reads and sum an Active argument's per-thread adjoints on the device (WP-091's trace of the 3D reverse step found 31 ms of its 57 ms between kernels in copies of those adjoints to the host). It works when the fork's Enzyme tests pass on the CPU and on CUDA, T-1332's dual comparison holds, the trapped-beam reverse gradients stay within #529's run-to-run spread, and the 2D and 3D reverse steps on the RTX 5090 are timed with the tape by columns and by records.
Outcome: the fork at 6e7fac6 passes its Enzyme tests, T-1330 to T-1332 and the electromagnetic suite on the RTX 5090, and takes one reverse step there from 164.8 to 92.8 ms in 3D and from 9.83 to 7.98 ms in 2D (the pull request's description); the device-side sum saved more than the tape by columns (37.7 against 21.9 ms in 3D), and a 20 ms host stall before a sort is left in the 3D step, its cause untested.
