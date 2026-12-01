### 5090 2d-dual4

Kernel time without a profiler (CUPTI launch records): 5.13 ms per step, kernels busy 5.13 ms per step. 37 of 39 compiled kernels joined to their per-instruction counters, holding 99.9 % of the kernel time.

| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | kept allocas (bytes; reasons) |
|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_kernel | 1, 1 (100.0) | 2.66 | 255 | 2872 | 19.2 | 15.7 | 0.0 | 24.7 | 1611.7 | 60 B; dynamic_index<br>500 B; dynamic_index |
| push_kernel | 1, 1 (100.0) | 0.97 | 255 | 2112 | 19.8 | 10.4 | 6.5 | 44.7 | 1198.7 | 20 B; escapes, memcpy<br>40 B; memcpy<br>64 B; escapes<br>120 B; escapes<br>96 B; escapes, memcpy<br>24 B; escapes |
| ionize_kernel | 1, 1 (100.0) | 0.04 | 255 | 1784 | 16.5 | 2.1 | 8.9 | 87.7 | 55.7 | 200 B; escapes<br>20 B; escapes<br>64 B; escapes<br>40 B; escapes<br>40 B; escapes, memcpy<br>80 B; escapes, memcpy<br>20 B; escapes, memcpy<br>40 B; memcpy<br>200 B; escapes, memcpy<br>8 B; constant offsets |
| refill_kernel | 1, 1 (100.0) | 0.01 | 67 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |
| load_atoms_kernel | 1, 1 (100.0) | 0.0 | 40 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |

**flux_patch_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/flux.jl:375` | 27604170 | 15447182 / 12156988 | 27604170 | 10.1 | 83011995 |
| `lib/ParticleMeshCore/src/flux_reference.jl:136` | 5807818 | 2270144 / 3537674 | 3106634 | 2.1 | 36136635 |
| `lib/ParticleMeshCore/src/flux_reference.jl:134` | 3606368 | 14368 / 3592000 | 3606368 | 1.3 | 14482944 |
| `lib/ParticleMeshCore/src/flux_reference.jl:83` | 3011364 | 334596 / 2676768 | 3011364 | 1.1 | 9055854 |
| `lib/ParticleMeshCore/src/flux_reference.jl:112` | 2959808 | 2959808 / 0 | 272992 | 1.1 | 22586496 |
| `lib/ParticleMeshCore/src/shapes.jl:57` | 2565236 | 1394150 / 1171086 | 0 | 0.9 | 9575195 |
| `lib/ParticleMeshCore/src/transfers.jl:184` | 1971396 | 0 / 1971396 | 1971396 | 0.7 | 7736652 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 1728746 | 1449916 / 278830 | 334596 | 0.6 | 5397851 |

**push_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/transfers.jl:177` | 9501498 | 4820103 / 4681395 | 6449922 | 5.4 | 49437003 |
| `lib/ParticleMeshCore/src/transfers.jl:204` | 8565219 | 4889457 / 3675762 | 8495865 | 4.9 | 34342792 |
| `lib/ParticleMeshCore/src/shapes.jl:61` | 4369302 | 1040310 / 3328992 | 0 | 2.5 | 17448354 |
| `lib/ParticleMeshCore/src/shapes.jl:67` | 3328992 | 0 / 3328992 | 0 | 1.9 | 13293984 |
| `lib/ParticleMeshCore/src/transfers.jl:206` | 2323359 | 2254005 / 69354 | 2323359 | 1.3 | 9278093 |
| `lib/ParticleMeshElectromagnetic/src/step.jl:98` | 1907235 | 1040310 / 866925 | 0 | 1.1 | 9693530 |
| `lib/ParticleMeshCore/src/shapes.jl:138` | 832248 | 138708 / 693540 | 832248 | 0.5 | 3323496 |
| `lib/ParticleMeshCore/src/shapes.jl:139` | 832248 | 832248 / 0 | 0 | 0.5 | 3323496 |

**ionize_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/shapes.jl:61` | 252504 | 60120 / 192384 | 0 | 3.3 | 1009260 |
| `lib/ParticleMeshCore/src/shapes.jl:67` | 192384 | 0 / 192384 | 0 | 2.5 | 768960 |
| `lib/ParticleMeshCore/src/transfers.jl:177` | 182364 | 180360 / 2004 | 2004 | 2.4 | 1401750 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:566` | 142284 | 84168 / 58116 | 0 | 1.9 | 752940 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:565` | 122244 | 66132 / 56112 | 0 | 1.6 | 640800 |
| `lib/ParticleMeshCore/src/transfers.jl:204` | 102204 | 0 / 102204 | 102204 | 1.3 | 408510 |
| `lib/ParticleMeshCore/src/shapes.jl:65` | 60120 | 60120 / 0 | 0 | 0.8 | 240300 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:551` | 50400 | 0 / 50400 | 0 | 0.7 | 403200 |

### 5090 2d-f32

Kernel time without a profiler (CUPTI launch records): 1.09 ms per step, kernels busy 1.09 ms per step. 34 of 38 compiled kernels joined to their per-instruction counters, holding 93.8 % of the kernel time.

| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | kept allocas (bytes; reasons) |
|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_kernel | 1, 1 (100.0) | 0.39 | 127 | 360 | 3.7 | 0.0 | 0.0 | 80.0 | 85.1 | 12 B; dynamic_index<br>100 B; dynamic_index |
| ionize_kernel | 1, 1 (100.0) | 0.01 | 106 | 80 | 2.1 | 0.0 | 1.2 | 94.2 | 1.5 | 40 B; escapes<br>8 B; escapes |
| refill_kernel | 1, 1 (100.0) | 0.0 | 43 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |
| load_atoms_kernel | 1, 1 (100.0) | 0.0 | 34 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |

**flux_patch_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/flux_reference.jl:136` | 545984 | 0 / 545984 | 0 | 1.1 | 4310400 |
| `lib/ParticleMeshCore/src/flux_reference.jl:112` | 531616 | 531616 / 0 | 0 | 1.1 | 4252928 |
| `lib/ParticleMeshCore/src/shapes.jl:57` | 501894 | 278830 / 223064 | 0 | 1.0 | 1915050 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 278830 | 278830 / 0 | 0 | 0.6 | 878342 |

**ionize_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:204` | 12024 | 12024 / 0 | 0 | 0.9 | 48060 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:551` | 10080 | 0 / 10080 | 0 | 0.7 | 80640 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:209` | 4216 | 4216 / 0 | 0 | 0.3 | 16463 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:564` | 2212 | 208 / 2004 | 0 | 0.2 | 16463 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:207` | 208 | 208 / 0 | 0 | 0.0 | 443 |

### 5090 3d-dual4

Kernel time without a profiler (CUPTI launch records): 210.03 ms per step, kernels busy 210.03 ms per step. 58 of 60 compiled kernels joined to their per-instruction counters, holding 100.0 % of the kernel time.

| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | kept allocas (bytes; reasons) |
|---|---|---|---|---|---|---|---|---|---|---|
| push_kernel | 1, 1 (100.0) | 86.51 | 255 | 10800 | 33.1 | 8.5 | 19.5 | 62.0 | 109284.3 | 20 B; escapes, memcpy<br>60 B; memcpy<br>64 B; escapes<br>20 B; escapes<br>140 B; escapes<br>144 B; escapes, memcpy<br>24 B; escapes |
| flux_patch_kernel | 10, 10 (100.0) | 77.95 | 255 | 1312 | 12.9 | 5.0 | 0.0 | 63.0 | 87547.1 | 60 B; dynamic_index<br>800 B; dynamic_index<br>400 B; dynamic_index<br>500 B; dynamic_index |
| ionize_kernel | 1, 1 (100.0) | 3.1 | 255 | 11024 | 33.7 | 8.0 | 20.3 | 62.5 | 3893.1 | 160 B; escapes<br>20 B; escapes<br>64 B; escapes<br>40 B; escapes<br>40 B; escapes, memcpy<br>80 B; escapes, memcpy<br>20 B; escapes, memcpy<br>40 B; memcpy<br>200 B; escapes, memcpy<br>8 B; constant offsets |
| load_atoms_kernel | 1, 1 (100.0) | 0.03 | 44 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |
| refill_kernel | 1, 1 (100.0) | 0.02 | 72 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |

**push_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `./operators.jl:605` | 973612224 | 861272352 / 112339872 | 224679744 | 18.0 | 3891551040 |
| `lib/ParticleMeshCore/src/transfers.jl:204` | 290789216 | 159726032 / 131063184 | 47386160 | 5.4 | 1875557600 |
| `./operators.jl:612` | 187233120 | 0 / 187233120 | 0 | 3.5 | 748375200 |
| `lib/ParticleMeshElectromagnetic/src/step.jl:115` | 176162672 | 43077552 / 133085120 | 176162672 | 3.3 | 1409301376 |
| `lib/ParticleMeshCore/src/shapes.jl:61` | 43687728 | 10401840 / 33285888 | 0 | 0.8 | 174620880 |
| `lib/ParticleMeshCore/src/shapes.jl:67` | 33285888 | 0 / 33285888 | 0 | 0.6 | 133044480 |
| `lib/ParticleMeshElectromagnetic/src/step.jl:98` | 18029856 | 10401840 / 7628016 | 0 | 0.3 | 87772400 |
| `lib/ParticleMeshCore/src/transfers.jl:206` | 9014928 | 9014928 / 0 | 9014928 | 0.2 | 72065760 |

**flux_patch_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/flux_reference.jl:112` | 263577600 | 263577600 / 0 | 0 | 2.7 | 1376870400 |
| `lib/ParticleMeshCore/src/shapes.jl:57` | 227569176 | 110303256 / 117265920 | 0 | 2.4 | 875683671 |
| `lib/ParticleMeshCore/src/flux.jl:375` | 196053960 | 143284296 / 52769664 | 196053960 | 2.0 | 602586550 |
| `lib/ParticleMeshCore/src/flux_reference.jl:136` | 177763536 | 921600 / 176841936 | 3120336 | 1.8 | 1392844380 |
| `lib/ParticleMeshCore/src/flux.jl:374` | 102607680 | 11726592 / 90881088 | 102607680 | 1.1 | 315372400 |
| `lib/ParticleMeshCore/src/flux_reference.jl:134` | 59904000 | 14745600 / 45158400 | 59904000 | 0.6 | 239616000 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 36645600 | 36645600 / 0 | 0 | 0.4 | 122578165 |
| `lib/ParticleMeshCore/src/flux.jl:327` | 33531582 | 14370678 / 19160904 | 33531582 | 0.3 | 97722380 |

**ionize_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `./operators.jl:605` | 37701612 | 33351426 / 4350186 | 8700372 | 18.9 | 150798024 |
| `lib/ParticleMeshCore/src/transfers.jl:204` | 11197701 | 6122484 / 5075217 | 1772298 | 5.6 | 72176832 |
| `./operators.jl:612` | 7250310 | 0 / 7250310 | 0 | 3.6 | 28999620 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:551` | 5066832 | 1280136 / 3786696 | 4887792 | 2.5 | 40534656 |
| `lib/ParticleMeshCore/src/shapes.jl:61` | 1691739 | 402795 / 1288944 | 0 | 0.8 | 6766578 |
| `lib/ParticleMeshCore/src/shapes.jl:67` | 1288944 | 0 / 1288944 | 0 | 0.6 | 5155488 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:566` | 635521 | 375942 / 259579 | 0 | 0.3 | 3365388 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:565` | 608668 | 358040 / 250628 | 17902 | 0.3 | 3007368 |

### 5090 3d-f32

Kernel time without a profiler (CUPTI launch records): 24.49 ms per step, kernels busy 24.49 ms per step. 50 of 52 compiled kernels joined to their per-instruction counters, holding 99.8 % of the kernel time.

| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | kept allocas (bytes; reasons) |
|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_kernel | 3, 3 (100.0) | 11.16 | 163 | 472 | 7.7 | 0.0 | 0.0 | 92.5 | 9826.7 | 12 B; dynamic_index<br>400 B; dynamic_index |
| ionize_kernel | 1, 1 (100.0) | 0.04 | 196 | 72 | 1.0 | 0.0 | 0.6 | 92.5 | 11.5 | 32 B; escapes<br>8 B; escapes |
| load_atoms_kernel | 1, 1 (100.0) | 0.01 | 35 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |
| refill_kernel | 1, 1 (100.0) | 0.0 | 47 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |

**flux_patch_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/flux_reference.jl:136` | 35251200 | 0 / 35251200 | 0 | 3.0 | 276480000 |
| `lib/ParticleMeshCore/src/flux_reference.jl:112` | 34560000 | 34560000 / 0 | 0 | 2.9 | 273715200 |
| `lib/ParticleMeshCore/src/shapes.jl:57` | 14500356 | 7807884 / 6692472 | 0 | 1.2 | 56597774 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 5205256 | 5205256 / 0 | 0 | 0.4 | 17382081 |
| `lib/ParticleMeshCore/src/shapes.jl:67` | 1115412 | 1115412 / 0 | 0 | 0.1 | 3400380 |
| `lib/ParticleMeshCore/src/shapes.jl:55` | 743608 | 743608 / 0 | 0 | 0.1 | 2303680 |
| `lib/ParticleMeshCore/src/shapes.jl:66` | 743608 | 743608 / 0 | 0 | 0.1 | 2266920 |

**ionize_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:144` | 53706 | 53706 / 0 | 0 | 0.5 | 214812 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:551` | 35808 | 0 / 35808 | 0 | 0.3 | 286464 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:149` | 18892 | 18892 / 0 | 0 | 0.2 | 73358 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:564` | 8951 | 0 / 8951 | 0 | 0.1 | 71604 |

### 5090 2d-rev

Kernel time without a profiler (CUPTI launch records): 3.74 ms per step, kernels busy 3.74 ms per step. 64 of 74 compiled kernels joined to their per-instruction counters, holding 99.4 % of the kernel time.

| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | kept allocas (bytes; reasons) |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_active | 25, 18 (99.3) | 1.34 | 199 | 128 | 0.1 | 0.0 | 0.1 | 82.8 | 4.4 | 28 B; dynamic_index<br>40 B; escapes<br>8 B; escapes<br>40 B; escapes, memcpy |
| aug_fwd | 25, 23 (99.4) | 1.31 | 130 | 80 | 0.0 | 0.0 | 0.0 | 97.0 | 1.5 | 40 B; escapes<br>8 B; escapes<br>28 B; dynamic_index |
| flux_patch_kernel | 1, 1 (100.0) | 0.26 | 127 | 360 | 3.9 | 0.0 | 0.0 | 80.7 | 84.1 | 12 B; dynamic_index<br>100 B; dynamic_index |
| flux_pullback_2d_kernel | 1, 1 (100.0) | 0.05 | 124 | 128 | 3.1 | 0.0 | 0.0 | 98.9 | 51.4 | 12 B; dynamic_index |

**flux_patch_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/flux_reference.jl:136` | 272992 | 0 / 272992 | 0 | 1.2 | 2155200 |
| `lib/ParticleMeshCore/src/flux_reference.jl:112` | 265808 | 265808 / 0 | 0 | 1.2 | 2126464 |
| `lib/ParticleMeshCore/src/shapes.jl:57` | 223668 | 124260 / 99408 | 0 | 1.0 | 899619 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 124260 | 124260 / 0 | 0 | 0.6 | 412071 |

**flux_pullback_2d_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/transfers.jl:94` | 401376 | 401376 / 0 | 0 | 1.6 | 1685398 |
| `lib/ParticleMeshCore/src/shapes.jl:57` | 150516 | 16724 / 133792 | 0 | 0.6 | 878424 |
| `lib/ParticleMeshCore/src/shapes.jl:90` | 100344 | 0 / 100344 | 0 | 0.4 | 802716 |
| `lib/ParticleMeshCore/src/shapes.jl:66` | 50172 | 50172 / 0 | 0 | 0.2 | 217375 |
| `lib/ParticleMeshCore/src/shapes.jl:67` | 50172 | 50172 / 0 | 0 | 0.2 | 209494 |
| `lib/ParticleMeshCore/src/shapes.jl:56` | 16724 | 16724 / 0 | 0 | 0.1 | 66893 |

### 5090 3d-rev

Kernel time without a profiler (CUPTI launch records): 104.02 ms per step, kernels busy 104.02 ms per step. 80 of 91 compiled kernels joined to their per-instruction counters, holding 71.9 % of the kernel time.

| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | kept allocas (bytes; reasons) |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_active | 29, 20 (44.1) | 52.26 | 255 | 712 | 0.7 | 0.7 | 0.0 | 16.9 | 219.0 | 28 B; dynamic_index<br>32 B; escapes<br>8 B; escapes<br>32 B; escapes, memcpy |
| aug_fwd | 29, 27 (99.7) | 24.87 | 255 | 104 | 0.2 | 0.2 | 0.0 | 80.4 | 315.2 | 32 B; escapes<br>8 B; escapes<br>28 B; dynamic_index |
| flux_patch_kernel | 3, 3 (100.0) | 11.19 | 163 | 472 | 7.8 | 0.0 | 0.0 | 92.4 | 9814.2 | 12 B; dynamic_index<br>400 B; dynamic_index |
| flux_pullback_3d_kernel | 1, 1 (100.0) | 2.14 | 145 | 376 | 2.1 | 0.0 | 0.0 | 97.2 | 2503.2 | 12 B; dynamic_index<br>16 B; dynamic_index |

**flux_patch_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/flux_reference.jl:136` | 35251200 | 0 / 35251200 | 0 | 3.0 | 276480000 |
| `lib/ParticleMeshCore/src/flux_reference.jl:112` | 34560000 | 34560000 / 0 | 0 | 2.9 | 273715200 |
| `lib/ParticleMeshCore/src/shapes.jl:57` | 14100489 | 7592571 / 6507918 | 0 | 1.2 | 55833990 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 5061714 | 5061714 / 0 | 0 | 0.4 | 17134007 |
| `lib/ParticleMeshCore/src/shapes.jl:67` | 1084653 | 1084653 / 0 | 0 | 0.1 | 3356949 |
| `lib/ParticleMeshCore/src/shapes.jl:55` | 723102 | 723102 / 0 | 0 | 0.1 | 2278322 |
| `lib/ParticleMeshCore/src/shapes.jl:66` | 723102 | 723102 / 0 | 0 | 0.1 | 2237966 |

**flux_pullback_3d_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/pullbacks.jl:253` | 15874968 | 15874968 / 0 | 0 | 0.9 | 115955910 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 7362304 | 7362304 / 0 | 0 | 0.4 | 30930550 |
| `lib/ParticleMeshCore/src/shapes.jl:57` | 3451080 | 690216 / 2760864 | 0 | 0.2 | 19487772 |
| `lib/ParticleMeshCore/src/shapes.jl:66` | 2070648 | 2070648 / 0 | 0 | 0.1 | 8597212 |
| `lib/ParticleMeshCore/src/shapes.jl:90` | 2070648 | 0 / 2070648 | 0 | 0.1 | 16565130 |
| `lib/ParticleMeshCore/src/pullbacks.jl:166` | 1840576 | 0 / 1840576 | 0 | 0.1 | 14724560 |
| `lib/ParticleMeshCore/src/pullbacks.jl:165` | 1380432 | 0 / 1380432 | 0 | 0.1 | 8282565 |
| `lib/ParticleMeshCore/src/shapes.jl:67` | 920288 | 920288 / 0 | 0 | 0.1 | 3835132 |

### inlined 2d-dual4

Kernel time without a profiler (CUPTI launch records): 4.26 ms per step, kernels busy 4.26 ms per step. 37 of 39 compiled kernels joined to their per-instruction counters, holding 99.8 % of the kernel time.

| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | kept allocas (bytes; reasons) |
|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_kernel | 1, 1 (100.0) | 2.69 | 255 | 2872 | 19.2 | 15.7 | 0.0 | 25.1 | 1611.7 | 60 B; dynamic_index<br>500 B; dynamic_index |
| ionize_kernel | 1, 1 (100.0) | 0.02 | 255 | 1048 | 12.2 | 4.2 | 3.6 | 84.7 | 32.2 | 200 B; escapes<br>40 B; escapes<br>40 B; escapes, memcpy<br>80 B; escapes, memcpy<br>20 B; escapes, memcpy<br>40 B; memcpy<br>200 B; escapes, memcpy<br>8 B; constant offsets |
| refill_kernel | 1, 1 (100.0) | 0.01 | 67 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |
| load_atoms_kernel | 1, 1 (100.0) | 0.0 | 40 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |

**flux_patch_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/flux.jl:375` | 27604170 | 15447182 / 12156988 | 27604170 | 10.1 | 83011500 |
| `lib/ParticleMeshCore/src/flux_reference.jl:136` | 5807818 | 2270144 / 3537674 | 3106634 | 2.1 | 36136620 |
| `lib/ParticleMeshCore/src/flux_reference.jl:134` | 3606368 | 14368 / 3592000 | 3606368 | 1.3 | 14482944 |
| `lib/ParticleMeshCore/src/flux_reference.jl:83` | 3011364 | 334596 / 2676768 | 3011364 | 1.1 | 9055800 |
| `lib/ParticleMeshCore/src/flux_reference.jl:112` | 2959808 | 2959808 / 0 | 272992 | 1.1 | 22586496 |
| `lib/ParticleMeshCore/src/shapes.jl:75` | 2565236 | 1394150 / 1171086 | 0 | 0.9 | 9575250 |
| `lib/ParticleMeshCore/src/transfers.jl:184` | 1971396 | 0 / 1971396 | 1971396 | 0.7 | 7736652 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 1728746 | 1449916 / 278830 | 334596 | 0.6 | 5397910 |

**ionize_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/transfers.jl:204` | 172344 | 10020 / 162324 | 172344 | 3.5 | 688860 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:566` | 142284 | 84168 / 58116 | 0 | 2.9 | 752940 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:565` | 122244 | 66132 / 56112 | 0 | 2.5 | 640800 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:564` | 56112 | 20040 / 36072 | 6012 | 1.1 | 264330 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:551` | 50400 | 0 / 50400 | 0 | 1.0 | 403200 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:204` | 12024 | 12024 / 0 | 0 | 0.2 | 48060 |
| `lib/ParticleMeshCore/src/shapes.jl:84` | 10020 | 0 / 10020 | 10020 | 0.2 | 40050 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:567` | 10020 | 10020 / 0 | 0 | 0.2 | 80100 |

### inlined 2d-rev

Kernel time without a profiler (CUPTI launch records): 3.69 ms per step, kernels busy 3.69 ms per step. 62 of 74 compiled kernels joined to their per-instruction counters, holding 74.8 % of the kernel time.

| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | kept allocas (bytes; reasons) |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_active | 25, 16 (31.4) | 1.33 | 199 | 128 | 0.3 | 0.0 | 0.2 | 82.8 | 4.4 | 28 B; dynamic_index<br>40 B; escapes<br>8 B; escapes<br>40 B; escapes, memcpy |
| aug_fwd | 25, 23 (99.5) | 1.27 | 130 | 80 | 0.0 | 0.0 | 0.0 | 97.4 | 1.5 | 40 B; escapes<br>8 B; escapes<br>28 B; dynamic_index |
| flux_patch_kernel | 1, 1 (100.0) | 0.26 | 127 | 360 | 3.9 | 0.0 | 0.0 | 80.3 | 84.1 | 12 B; dynamic_index<br>100 B; dynamic_index |
| flux_pullback_2d_kernel | 1, 1 (100.0) | 0.05 | 124 | 128 | 3.1 | 0.0 | 0.0 | 98.9 | 51.4 | 12 B; dynamic_index |

**flux_patch_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/flux_reference.jl:136` | 272992 | 0 / 272992 | 0 | 1.2 | 2155200 |
| `lib/ParticleMeshCore/src/flux_reference.jl:112` | 265808 | 265808 / 0 | 0 | 1.2 | 2126464 |
| `lib/ParticleMeshCore/src/shapes.jl:75` | 223668 | 124260 / 99408 | 0 | 1.0 | 899619 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 124260 | 124260 / 0 | 0 | 0.6 | 412071 |

**flux_pullback_2d_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/transfers.jl:94` | 401376 | 401376 / 0 | 0 | 1.6 | 1685398 |
| `lib/ParticleMeshCore/src/shapes.jl:75` | 150516 | 16724 / 133792 | 0 | 0.6 | 878424 |
| `lib/ParticleMeshCore/src/shapes.jl:108` | 100344 | 0 / 100344 | 0 | 0.4 | 802716 |
| `lib/ParticleMeshCore/src/shapes.jl:85` | 50172 | 50172 / 0 | 0 | 0.2 | 209494 |
| `lib/ParticleMeshCore/src/shapes.jl:84` | 50172 | 50172 / 0 | 0 | 0.2 | 217375 |
| `lib/ParticleMeshCore/src/shapes.jl:74` | 16724 | 16724 / 0 | 0 | 0.1 | 66893 |

### inlined 3d-dual4

Kernel time without a profiler (CUPTI launch records): 122.29 ms per step, kernels busy 122.29 ms per step. 58 of 60 compiled kernels joined to their per-instruction counters, holding 100.0 % of the kernel time.

| kernel | specializations, joined (% of its time) | ms per step | registers | stack frame B | local accesses % of executed | tagged spills % | through a generic address % | local-load sectors served by L1 % | local-store MB per step to L2 | kept allocas (bytes; reasons) |
|---|---|---|---|---|---|---|---|---|---|---|
| flux_patch_kernel | 10, 10 (100.0) | 76.38 | 255 | 1312 | 12.9 | 5.0 | 0.0 | 63.8 | 87547.1 | 60 B; dynamic_index<br>800 B; dynamic_index<br>400 B; dynamic_index<br>500 B; dynamic_index |
| push_kernel | 1, 1 (100.0) | 2.82 | 255 | 80 | 0.2 | 0.2 | 0.0 | 48.3 | 325.2 | – |
| ionize_kernel | 1, 1 (100.0) | 0.7 | 255 | 3056 | 14.0 | 10.7 | 1.5 | 55.0 | 738.5 | 160 B; escapes<br>40 B; escapes<br>40 B; escapes, memcpy<br>80 B; escapes, memcpy<br>20 B; escapes, memcpy<br>40 B; memcpy<br>200 B; escapes, memcpy<br>8 B; constant offsets |
| load_atoms_kernel | 1, 1 (100.0) | 0.03 | 44 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |
| refill_kernel | 1, 1 (100.0) | 0.02 | 72 | 64 | 0.0 | 0.0 | 0.0 | – | 0.0 | 28 B; dynamic_index |

**flux_patch_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/flux_reference.jl:112` | 263577600 | 263577600 / 0 | 0 | 2.7 | 1376870400 |
| `lib/ParticleMeshCore/src/shapes.jl:75` | 227573523 | 110305363 / 117268160 | 0 | 2.4 | 875683684 |
| `lib/ParticleMeshCore/src/flux.jl:375` | 196057705 | 143287033 / 52770672 | 196057705 | 2.0 | 602586550 |
| `lib/ParticleMeshCore/src/flux_reference.jl:136` | 177763578 | 921600 / 176841978 | 3120378 | 1.8 | 1392844380 |
| `lib/ParticleMeshCore/src/flux.jl:374` | 102609640 | 11726816 / 90882824 | 102609640 | 1.1 | 315372400 |
| `lib/ParticleMeshCore/src/flux_reference.jl:134` | 59904000 | 14745600 / 45158400 | 59904000 | 0.6 | 239616000 |
| `lib/ParticleMeshCore/src/transfers.jl:94` | 36646300 | 36646300 / 0 | 0 | 0.4 | 122577070 |
| `lib/ParticleMeshCore/src/flux.jl:327` | 33531904 | 14370816 / 19161088 | 33531904 | 0.3 | 97722198 |

**ionize_kernel**, local accesses by source line (executions summed over its launches; the line is where the access is, see GPUDiagnostics' limits):

| line | executed | loads / stores | tagged spills | share of the kernel's executed % | L2 sectors addressed |
|---|---|---|---|---|---|
| `lib/ParticleMeshCore/src/transfers.jl:204` | 3517743 | 492305 / 3025438 | 3517743 | 6.9 | 14929434 |
| `lib/ParticleMeshCore/src/shapes.jl:33` | 1253140 | 358040 / 895100 | 1253140 | 2.5 | 5227092 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:566` | 635521 | 375942 / 259579 | 0 | 1.2 | 3365388 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:565` | 546011 | 295383 / 250628 | 0 | 1.1 | 2864160 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:564` | 286432 | 89510 / 196922 | 62657 | 0.6 | 1324674 |
| `lib/ParticleMeshElectromagnetic/src/pushers.jl:41` | 216147 | 138975 / 77172 | 216147 | 0.4 | 407176 |
| `lib/ParticleMeshElectromagnetic/src/ionization.jl:551` | 179040 | 0 / 179040 | 0 | 0.4 | 1432320 |
| `lib/ParticleMeshCore/src/shapes.jl:75` | 125314 | 17902 / 107412 | 125314 | 0.2 | 501228 |

