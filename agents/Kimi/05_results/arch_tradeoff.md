# 架构权衡定量比较（28 nm-class, 1 V, 6 GS/s, 7 bit）

| 架构 | 比较器数 | 功耗 (mW) | 面积 (µm²) | 延迟 (cyc) | 关键问题 |
|---|---|---|---|---|---|
| 7b Flash (127 cmp) | 127 | 32.5 | 8215 | 1 | input cap ~250fF loads TI front-end; offset cal per cmp; power/area worst |
| 2-step Flash 4b+4b | 30 | 12.0 | 4850 | 2 | needs high-speed linear RA (gain 16) settling in <80ps: not feasible at 6GS/s |
| 7b async SAR | 1 | 3.0 | 2500 | 1 | needs 7 decisions in 167ps = 24ps/cycle incl. DAC settling: infeasible in voltage domain |
| 7b loop-unrolled SAR | 7 | 6.0 | 3000 | 1 | matched gate delays, PVT/mismatch sensitive |
| Current-domain 3x3b pipe | 21 | 7.6 | 6000 | 3 | FVF gm + IDAC; no ref buffer; gm linearity & current-domain cal complex |
| 1b SQ pipeline | 25 | 7.9 | 8925 | 5 | 2 cmp/stage + feed-forward logic; overkill at 6GS/s |
| 1b/stage diff-sampling SF pipe (chosen) | 10 | 7.0 | 8950 | 5 | no RA/opamp; cmp gets full half-cycle; passive gain; lowest power/area |
