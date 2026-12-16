# INT8 decode experiment on a Modal T4

Measured in [int8.json](int8.json), commit `86e7d8f`. Run `modal run tools/modal_decode.py` at that commit to reproduce. The experiment is in the branch history and was removed from the final runner after timing it.

We compared two passes over the same ten RULER prompts (five tasks, two examples each at 4K) on the same model instance, alternating the order. Both modes prefill in FP16. The experimental path stores extra INT8 weights for QKV, attention output and both MLP matrices, with one FP32 scale per 128 weights. It uses a custom CUDA matrix-vector kernel for single-token steps. The output head stays in FP16. The paired test keeps both sets of weights resident in both modes, so the peak memory fields do not measure the difference. The extra projection weights and scales cost about 3.0 GiB per model (estimate from config).

| Mode | Median decode tok/s | Mean score | Identical to FP16 |
|---|---:|---:|---:|
| FP16 | 15.86 | 100 | 10/10 |
| INT8 | 15.835 | 100 | 9/10 |

The median of paired INT8/FP16 decode rates was 0.999×. INT8 setup took 0.734 s. The [first kernel](first.log) at `69f568a` read fewer bytes per thread and measured 15.45 vs 15.285 tok/s in FP16. Only the logged measurements survived that run because the original client failed to deserialize GPU tensors. The second run serialized results on the worker and passed all 25 tests including the experimental kernel test. Neither run justifies the memory cost. These results apply to this implementation and workload.
