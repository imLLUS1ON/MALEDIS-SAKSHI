# F1 experiments (31 October 2026)

CIB and DMD remain excluded. HumAID remains evaluation-only. Existing checkpoints are preserved.

The current HF task export has 1,856 train/dev rows violating the informativeness/humanitarian hierarchy. Do not relabel these automatically. Recover original all/agreed annotations before claiming benchmark comparability or enabling auxiliary heads. Counts: train 1,310; dev 546.

Training now normalizes each head over its labelled examples across an accumulation group, after modality masking. This corrects averaging unequal microbatch means. CPU batches are buffered; GPU graphs are processed one at a time. Dev logs include per-class precision, recall, F1 and support.

Run a fresh baseline with configs/classifier/crisismmd_local.yaml using the corrected trainer, then compare configs/classifier/crisismmd_local_lr1e5.yaml (only text learning rate changed to 1e-5). Do not resume old runs after implementation changes. Both use seed 0 and effective batch 32. Compare best dev selection score and individual head/per-class scores; no improvement is guaranteed. Test data remains untouched.

Oversampling is deferred until corrected dev diagnostics establish which classes need it. Text-only, image-only and no-attention comparisons follow; original modality labels are required for the specified B1/B2 protocol. No training was started by this preparation step.
