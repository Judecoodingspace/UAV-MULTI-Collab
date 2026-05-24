# Semantic Fusion Mainline and Selector Handoff

## Why This Note Exists

This note preserves the current conversation so future Codex sessions can
resume without re-explaining the project shift, the validated results, and the
next paper-facing direction.

Future conversations should read this note when the task involves:

- current paper framing
- backend semantic fusion experiments
- communication-aware selector design
- how to position old split/offload results

## Background

The project has already shifted away from the old question:

> can split YOLO beat full-local or full-offload on latency/energy?

The active question is now:

> under degraded multi-UAV observations, should the front UAV send only final
> bbox results or richer proposal metadata, and can a back UAV/backend semantic
> fusion step improve detection quality under communication cost?

The validated mainline is `B3_TUNED`, not split-feature execution.

## Confirmed Conclusions

1. `B3_TUNED` is the current main research strategy.
   - non-fog 6-scenario VisDrone formal mean vs `B0`:
     - precision `-0.003590`
     - recall `+0.024123`
     - F1 `+0.011585`
     - small recall `+0.024242`
     - latency `+13.648764 ms`
     - payload `+4683.956667 bytes`
   - This supports a balanced quality-improvement claim, not a pure precision
     improvement claim.

2. The older default `B3` is recall-first, not balanced.
   - It recovers more targets but introduces too many false positives.
   - Keep it only as a legacy/reference setting.

3. Rule-based ROI fallback is currently a negative result.
   - triggered-subset analysis and changed-subset analysis are useful tools
   - but the heuristic `ROI feature fallback` path did not outperform
     `B3_TUNED`
   - do not continue tuning this heuristic path as the mainline

4. `feature split` should not be presented as the current main contribution.
   - It remains a high-cost reference / system primitive / optional upper-bound
     representation
   - The current paper should not be framed as "split YOLO is better than full
     local"

5. The old queue/distance/load matching idea is still useful, but only after
   reframing the problem.
   - old selector question: who should execute the full detection task?
   - current useful question: given local detection already exists, should the
     system trigger collaboration, which representation should be sent, and
     which back UAV/backend should receive it?

6. The right systems story is:
   - local full YOLO is the mandatory base path
   - semantic fusion is an opportunistic enhancement path
   - the system should choose collaboration only when expected perception gain
     is worth the extra link/queue/payload cost

7. The selector action space should be changed from execution-mode selection to
   collaboration/representation selection.
   - `none` / local only
   - `bbox_only`
   - `proposal_rich (B3_TUNED)`
   - optional `back_uav_id`

8. If a learned selector is introduced, do not add RL just for appearance.
   - best near-term direction:
     - analytical communication/queue model
     - learned semantic-gain predictor
     - `GNN + constrained contextual bandit / offline policy learning`
   - use `MAPPO` only as a stronger RL baseline if the environment is upgraded
     to true sequential queue dynamics over time

## Effective Commands

Project bootstrap for a new Codex session:

```bash
sed -n '1,260p' AGENTS.md
sed -n '1,220p' README.md
sed -n '1,320p' summary_md/current_status.md
sed -n '1,240p' summary_md/multi_uav_backend_fusion_summary.md
sed -n '1,260p' summary_md/swarm_selection_skeleton.md
git status --short
```

Current main formal result card:

```bash
sed -n '1,240p' summary_md/experiments/2026-4-28/exp_20260428_004_backend_fusion_visdrone_tuned_formal_n100.md
```

Current ROI negative-result cards:

```bash
sed -n '1,240p' summary_md/experiments/2026-4-28/exp_20260428_005_roi_fallback_pilot.md
sed -n '1,260p' summary_md/experiments/2026-4-28/exp_20260428_006_roi_triggered_subset_eval.md
sed -n '1,260p' summary_md/experiments/2026-4-28/exp_20260428_007_roi_changed_subset_and_v2_pilot.md
```

Current selector-layer entry points:

```bash
sed -n '1,240p' scripts/build_swarm_performance_bank.py
sed -n '1,280p' src/swarm_selection/selector.py
sed -n '1,260p' summary_md/swarm_selection_skeleton.md
```

## Failed Attempts

- framing the main research question as "split YOLO vs full-local/full-offload"
  is no longer supported by the current evidence
- default `B3` thresholds improved recall but hurt F1 too much
- heuristic ROI fallback did not produce stable gains over `B3_TUNED`
- a selector that chooses among full execution actions tends to collapse to
  local full YOLO, so that is not the right decision layer for the new paper

## Files / Outputs

Main docs:

```text
AGENTS.md
README.md
summary_md/current_status.md
summary_md/multi_uav_backend_fusion_summary.md
summary_md/swarm_selection_skeleton.md
summary_md/codex_notes/20260419_semantic_fusion_selector_handoff.md
```

Main experiment cards:

```text
summary_md/experiments/2026-4-28/exp_20260428_003_backend_fusion_b3_threshold_sweep.md
summary_md/experiments/2026-4-28/exp_20260428_004_backend_fusion_visdrone_tuned_formal_n100.md
summary_md/experiments/2026-4-28/exp_20260428_005_roi_fallback_pilot.md
summary_md/experiments/2026-4-28/exp_20260428_006_roi_triggered_subset_eval.md
summary_md/experiments/2026-4-28/exp_20260428_007_roi_changed_subset_and_v2_pilot.md
```

Key outputs:

```text
outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/
outputs/backend_review/roi_fallback_pilot_cfg1/
outputs/backend_review/roi_fallback_pilot_cfg2/
outputs/backend_review/roi_fallback_v2_pilot_cfg1/
outputs/backend_review/roi_fallback_v2_pilot_cfg2/
outputs/backend_review/roi_fallback_v2_pilot_cfg3/
```

## Current State

The project is ready to move from:

- proving backend semantic fusion quality (`B3_TUNED`)

to:

- integrating communication-aware scenario reasoning on top of it

The cleanest paper framing now is:

> task-oriented semantic communication for multi-UAV collaborative detection
> under degradation and communication constraints

The next selector should not replace local detection. It should decide the
incremental collaboration strategy above the local baseline.

## Suggested Next Conversation Prompt

Use this exact prompt in the next conversation if you want Codex to resume
quickly:

```text
先阅读 AGENTS.md、README.md、summary_md/current_status.md、
summary_md/multi_uav_backend_fusion_summary.md、
summary_md/swarm_selection_skeleton.md、以及
summary_md/codex_notes/20260419_semantic_fusion_selector_handoff.md。

当前主线是 B3_TUNED 的前后侧 proposal-level semantic fusion，不再把 split
YOLO 作为主贡献。请基于现有代码和文档，继续推进 communication-aware
selector / paper framing 的下一步工作，并先汇报你理解到的当前项目状态、
风险点和建议的最小下一步。
```

## Next Actions

- [ ] extend the selector framing from execution selection to collaboration
      representation selection
- [ ] decide the minimum action space:
      `none / bbox_only / proposal_rich(B3_TUNED) + back_uav`
- [ ] add representation-level cost-quality records into the swarm/performance
      bank
- [ ] define the utility target as incremental gain over local baseline, not
      absolute winner-only latency/F1
- [ ] choose whether the first selector is:
      - heuristic baseline + learned gain predictor
      - or `GNN + constrained contextual bandit`
