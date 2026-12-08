# Follow-up experiment protocol (not executed)

## Findings from the published results

- The detector weights are already shared and frozen for all adaptive arms. Independent per-L checkpoints are not the proposed solution.
- The original objective already includes measured forward latency: native detection loss / mean train G4 loss + lambda * route p50 / G4 p50. Its published costs (G2 9.3622, G4 9.3350, G8 9.3688 ms) are almost flat; G8 is not measured faster than G4.
- Distinguish the eight-candidate development oracle at lambda=2 (+0.6943 percentage points) from the actual three-candidate selector oracle at lambda=1 (+0.5138 pp). Neither is a deployable method or an upper bound on COCO AP.
- The selected epoch's development routing accuracy is 34.0%, compared with a development majority-label reference of 171/500=34.2%. This reference is descriptive, not a trained baseline. Hard-label accuracy can penalize near ties; cost regret and detection AP are also needed.
- Existing full-val shuffle has five trials (mean 40.2392%, SD 0.0270 pp). It does not establish statistical significance or equivalence. The learned assignment is only +0.0448 pp above that mean and -0.0037 pp below G4.
- Existing G4 before/after timing is useful but not randomized paired timing. Do not subtract separately measured p50 values to infer preprocessing/NMS duration.
- Cross-area already has full-val AP and boundary recall, K/V pooling diagnostics and a matched fine-tuning pilot. Full-val fine-tuned AP, multiple training seeds and uncertainty estimates are not established. Defer further fine-tuning unless the pilot degradation is resolved. Cross-area full-val accuracy improvements are below 0.01 pp.

## A. Paired timing and GPU diagnostics

Run after the root setup. Use the existing selector checkpoint and a new output path. Tune only with train/dev data, not the final val2017 split.

~~~bash
"$PY" "$STUDY_ROOT/adaptive/profile_area_latency.py" \
  --repo "$AUTHOR_REPO" --weights "$WEIGHTS" \
  --source "$COCO_PREP/coco/dev/images.json" \
  --selector "$RUN_ROOT/adaptive/selector-train2000/selector.pt" \
  --device "$DEVICE" --images 100 --repeats 5 --warmup 30 \
  --diagnostic-images 20 --seed 42 --trace \
  --out "$RUN_ROOT/adaptive/profile-dev-v1"
~~~

Outputs:
- paired_samples.csv: same image and repeat, randomized arm order, uninstrumented wall times.
- timing_summary.json: mean/p50/p95, paired differences vs G4, environment and checkpoint metadata.
- diagnostic_stages.json: separate CUDA event measurements of top-level layers, P4/P5 AAttn, pooling, MLP and routing wall time. These are inclusive and nested, not additive. The routing wall time includes the argmax.item synchronization and potentially queued prior work.
- Optional trace files and operator tables: inspect matmul, softmax, layout conversion, convolution, host-device synchronization and postprocessing. Kernel time is not whole-model latency.
- area_costs.json: measured fixed-route forward p50 values, directly accepted by the existing training script.

Use an otherwise idle GPU and record GPU utilization/clocks and driver (nvidia-smi). Repeat the run independently. If P4 AAttn improves but full forward does not, inspect the fraction spent in attention and other fixed work. If P4 does not improve, inspect kernel shapes, memory traffic and launch overhead; a trace alone does not prove memory-bandwidth saturation. Use Nsight Compute for hardware counters if needed. If no reliable route latency advantage is found, do not claim a speedup or force a latency-based policy.

## B. Development-only cost sweep

The previous objective is not replaced without evidence. First use the new paired cost table and cached detector features/losses to sweep lambda and seeds, without training the detector again.

~~~bash
"$PY" "$STUDY_ROOT/adaptive/sweep_selector_cost.py" \
  --cache-run "$RUN_ROOT/adaptive/selector-train2000" \
  --profile-run "$RUN_ROOT/adaptive/profile-dev-v1" \
  --lambdas 0 0.25 0.5 1 2 4 --seeds 42 43 44 \
  --out "$RUN_ROOT/adaptive/cost-sweep-v1"
~~~

If the original cache files are unavailable, rerun the existing training command on the same disjoint train/dev manifests to regenerate them. The sweep trains the MLP on CPU and records that deviation from the original GPU training. Compare development loss, estimated cost, G4 regret, majority reference, route counts and seed variability. Do not compare raw objectives across different lambda values. Establish the desired latency/accuracy tradeoff before selecting a checkpoint; account for selector overhead separately. Estimated forward is a weighted average of fixed-route p50 values, not measured adaptive p50. Only evaluate the selected checkpoint on val2017 using the existing eval_area_selector.py command, including the fixed-run shuffle reference. A strict new confirmatory claim would require a previously untouched test set because val2017 has already been inspected in this project.

## Status

Scripts and protocol added for review; no RTX 3090 execution, new AP, latency or profiling measurements are claimed here. Do not overwrite historical results. The scripts require a runtime smoke test on the pinned author repository and real checkpoints before scientific use.
