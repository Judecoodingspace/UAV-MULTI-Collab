# AGENTS.md

Repository-level instructions for Codex and future research agents.

Purpose: keep this Jetson / multi-UAV perception project reproducible across
long conversations, changing hypotheses, and many experiment branches.

This file is operational. At the beginning of every new conversation, read it
before making plans or running experiments.

---

## 1. Current Project Identity

This repository is a migrated research experiment repo for Jetson Orin NX
multi-UAV perception collaboration.

The earlier phases built split-YOLO system baselines:

- phase-1: local `prefix -> payload -> suffix` split/codec profiling
- phase-2: real Jetson-to-server `A0/A1/A2/A3/A4` execution-mode measurements
- swarm selection: multi-UAV geometry, A2A/A2G link, load, and action selection

The earlier backend-fusion phase shifted the project from split execution to
semantic metadata collaboration:

> Compare whether front-side UAVs should transmit final `bbox` only or richer
> `proposal_all / proposal_rich` metadata, and whether a back-side UAV/backend
> semantic fusion step improves detection quality under environmental
> degradation.

Do not frame the current main problem as "prove split YOLO is faster or more
energy-efficient than full local/offload". Those old results are now cost
baselines and system primitives.

The current expansion target is broader than the existing one-front-to-one-back
pair selector:

> Move toward multi-front / multi-back UAV collaboration with shared link
> capacity, queue contention, back-end compute limits, representation
> selection, and semantic-gain prediction under uncertainty.

Important stance:

- independent greedy front-to-back choice is a baseline, not the final system
  algorithm
- ridge prediction is a baseline, not a final semantic-gain predictor
- YOLO latent / `H` features are not rejected; current poor results only show
  that high-dimensional latent features plus small-data linear ridge are not
  enough
- future experiments should consider capacity-aware matching, min-cost flow,
  auction/CBBA, rolling-horizon scheduling, compact latent features, and
  nonlinear gain predictors

Current representation strategies:

- `B0 bbox_only_post_nms`: final bbox metadata only
- `B1 proposal_rich_low_conf`: low-confidence proposal metadata (`proposal_all`)
- `B2 proposal_rich_backend_review`: backend fuses proposal sets directly
- `B3 proposal_rich_backend_augment`: backend keeps base bbox and appends
  multi-source supported new targets
- `S0/S1/S2 split_*`: optional high-payload split-feature references, not the
  first-priority experiment

---

## 2. Required Bootstrap for Every New Conversation

Before answering project-level questions or changing files, inspect these files
in this order:

1. `AGENTS.md`
2. `README.md`
3. `summary_md/current_experiment_stage.md` if it exists
4. `summary_md/experiments/INDEX.md` if it exists
5. `summary_md/current_status.md` only if historical detail is needed
6. `summary_md/multi_uav_backend_fusion_summary.md` only if backend-fusion
   history is needed
7. `summary_md/swarm_selection_skeleton.md` only if old swarm-selection context
   is needed
8. `summary_md/phase2_execution_mode_runbook.md` only if the task touches
   phase-2 execution actions
9. `git status --short`

If `git status --short` reports that the migrated checkout is not a Git
worktree, record that fact and continue from the filesystem state.

If the user asks about the current state of experiments, also inspect:

- the relevant rows in `summary_md/experiments/INDEX.md`
- only the specific experiment card(s) needed for the question
- only the specific output directory named by the user or by the experiment card

When a new conversation starts and context is missing, do not ask the user to
repeat the full background. Reconstruct it from the files above and ask only for
the missing decision if needed.

### Context and Token Discipline

This migrated project contains many historical outputs and rejected ideas. To
avoid wasting context:

- do not bulk-print large CSVs, logs, all experiment cards, or full `outputs/`
  trees
- use `summary_md/current_experiment_stage.md` and
  `summary_md/experiments/INDEX.md` as the default compact entry points
- use `head`, `tail`, targeted `rg`, or small aggregations for CSV inspection
- do not re-litigate rejected ideas unless the user asks or a new hypothesis
  changes the evidence
- when a result is reusable, summarize it in a tracked Markdown note instead of
  relying on terminal logs

---

## 3. Canonical Directory Map

Use the repository as it exists now; do not impose a generic new layout.

Tracked / source-like directories:

```text
src/                  reusable Python modules
scripts/              stable CLI entry points
configs/              JSON/YAML experiment configs and scenarios
tests/                unit tests and regression checks
summary_md/           tracked research notes, handoffs, conclusions
README.md             public/current project orientation
AGENTS.md             agent workflow and continuity rules
```

Ignored / artifact directories:

```text
data/                 datasets and local image sets
weights/              model checkpoints, including weights/best.pt
outputs/              generated experiment outputs
runs/                 optional generated runs
review_drafts/        paper/report draft artifacts
```

Important rule:

> Durable conclusions belong in `summary_md/`, not only in `outputs/`.

`outputs/` is ignored by Git and can become cluttered. Use it for raw run
artifacts, but summarize reusable knowledge into tracked Markdown files.

Recommended future note subdirectories:

```text
summary_md/codex_notes/        condensed useful conversation records
summary_md/experiments/        formal experiment cards
summary_md/decisions/          decision records
```

Create these directories when first needed.

Avoid using `outputs/docs/` for durable notes. It is under ignored output space
and is easy to lose.

---

## 4. Current Data, Weights, and Class Mapping

Current visible active assets in this migrated checkout:

```text
weights/best.pt
data/VisDrone2019-DET-val/
data/visdrone_det_yolo/
```

Do not use `weights/yolov8n.pt` for the current backend-fusion quality
experiments unless the user explicitly asks for a COCO baseline.

Known class mapping in this workspace:

- `weights/best.pt` uses a VisDrone-style class map.
- `car` is predicted class `3`.
- VisDrone YOLO GT labels use `3=car`.

Therefore, for current VisDrone car evaluation:

```text
--gt-category-id 3
--pred-class-id 3
--target-class-id 3
```

Historical task_3 experiments used `0=car` in GT and `3=car` in predictions.
Only use task_3 commands if that dataset is present in the current checkout.

DroneVehicle notes:

- converted DroneVehicle all-vehicle GT uses `0=vehicle`
- fair all-vehicle prediction merges VisDrone classes `3 4 5 8`
- current DroneVehicle output CSVs may exist even when the raw converted
  dataset directory is not present in the migrated checkout

If a checkpoint changes, verify the class map before running:

```bash
python - <<'PY'
from ultralytics import YOLO
print(YOLO("weights/best.pt").model.names)
PY
```

Record any changed mapping in the experiment card and in the final response.

---

## 5. Jetson CUDA Rule

Formal Jetson experiments must run on `cuda:0` unless the experiment is
explicitly a CPU baseline.

Known Codex environment issue:

- The default sandbox can hide Jetson GPU device nodes.
- In that sandbox, `/dev/nvmap` and `/dev/nvhost-*gpu` may be missing.
- `torch.cuda.is_available()` then returns `False` and errors such as
  `NvRmMemInitNvmap failed`.
- This does not mean Jetson CUDA is broken.

Before concluding CUDA is unavailable, check outside the restricted sandbox:

```bash
ls -l /dev/nvmap /dev/nvhost-gpu /dev/nvhost-ctrl-gpu /dev/nvhost-as-gpu
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

Expected working result on this Jetson:

```text
torch.cuda.is_available() == True
device name: Orin
```

When using Codex tools for GPU runs, request escalated execution if needed so
the command can access Jetson device nodes. CPU smoke runs are acceptable only
to debug command wiring or CSV generation. Do not treat CPU timings as formal
Jetson inference results.

Use `YOLO_CONFIG_DIR=/tmp` or `/tmp/ultralytics` to avoid Ultralytics writing
into a non-writable user config path.

---

## 6. Backend-Fusion Protocol and Current Reference Outputs

The main script is:

```text
scripts/run_backend_review_experiment.py
```

Backend-fusion experiments are now baseline/reference experiments for the
larger multi-UAV assignment and semantic-gain prediction work. For current
VisDrone runs, use `data/visdrone_det_yolo` and class `3=car`.

Example VisDrone metadata-only run with `--skip-split`:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/visdrone_det_yolo/images/val \
  --weights weights/best.pt \
  --output-dir outputs/backend_review/<RUN_ID> \
  --device cuda:0 \
  --degradation-scenario <SCENARIO> \
  --gt-yolo-dir data/visdrone_det_yolo \
  --gt-split val \
  --gt-category-id 3 \
  --pred-class-id 3 \
  --target-class-id 3 \
  --max-images <N> \
  --runs 1 \
  --skip-split
```

Current reference scenarios:

- scenarios: `clean`, `blur_heavy`, `dark_heavy`, `downscale_0.25`, `fog`,
  `occlusion`, `mixed`
- actions: `B0`, `B1`, `B2_RECALL`, `B3_TUNED`
- weights: `weights/best.pt`
- device: `cuda:0`
- image count: `100` for VisDrone controlled degradation reference, full split
  only when runtime and output size are justified

Always run a small smoke before a full matrix:

```text
outputs/backend_review_smoke/<short_name>/
```

Then run formal outputs under:

```text
outputs/backend_review/YYYYMMDD_<scenario>_<weights_tag>_n<N>/
```

Primary output files:

```text
candidate_detail.csv
backend_review_detail.csv
scale_aware_gt.csv
cost_quality_summary.csv
task_winner_map.csv
```

Read `cost_quality_summary.csv` and `scale_aware_gt.csv` after every run. A run
is not complete until the key metrics are summarized in tracked Markdown.

Only after `B0/B1/B2/B3` are understood should split-feature references be run.
If needed, keep the split reference narrow:

- `p5+fp16`
- `p5+int8 @ 512x640`

Do not launch a full `p3/p4/p5 x fp16/int8/int4` matrix unless there is a
specific reason.

Current validated main VisDrone reference:

```text
outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/
```

Non-fog mean `B3_TUNED - B0`:

```text
delta precision:    -0.003590
delta recall:       +0.024123
delta F1:           +0.011585
delta small recall: +0.024242
delta latency:      +13.648764 ms
delta payload:      +4683.956667 bytes
```

Current visible full DroneVehicle output:

```text
outputs/backend_review/20260509_dronevehicle_rgb_raw_all_vehicle_pred_best_full_b2recall_b3tuned/
```

Full DroneVehicle key rows:

| Action | F1 | Recall | Small Recall | Latency ms | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `B0` | 0.716549 | 0.613080 | 0.624816 | 43.597331 | 1425.698434 |
| `B2_RECALL` | 0.716934 | 0.670510 | 0.683944 | 51.680981 | 5518.807352 |
| `B3_TUNED` | 0.722269 | 0.632669 | 0.644431 | 51.920540 | 5518.807352 |

The DroneVehicle raw dataset may not be present in the migrated checkout even
when these output CSVs are present.

---

## 7. Multi-Agent and Predictor Expansion Direction

The current pair-level selector is an independent greedy baseline. The next
system-level experiments should evaluate multi-front / multi-back assignment
under shared queue and link contention.

Recommended first algorithm baselines:

```text
independent_greedy
capacity_aware_greedy
global_matching / min-cost flow
auction or CBBA-style distributed assignment
rolling-horizon scheduling
```

Predictor work should not stop at ridge. Treat ridge as a baseline and test
compact/nonlinear variants before rejecting YOLO latent features:

- PCA or random projection on latent features
- layer-wise pooled YOLO latent statistics
- gradient boosting or shallow MLP with strict validation
- utility prediction for `B2_RECALL` and `B3_TUNED`
- uncertainty-aware trigger thresholds and false-trigger constraints

---

## 8. Experiment Lifecycle

Every formal experiment should follow this lifecycle:

```text
Idea -> Hypothesis -> Config/Command -> Smoke -> Full Run -> Metrics -> Interpretation -> Decision
```

Before a formal run, define:

- experiment ID
- hypothesis
- dataset and split
- weights and class mapping
- degradation scenario
- device/backend (`cuda:0` unless CPU baseline)
- output directory
- success/failure criteria

Use stable experiment IDs:

```text
exp_YYYYMMDD_001_short_name
```

Example:

```text
exp_20260419_001_backend_fusion_mixed_best_n100
```

For a formal run, create or update an experiment card:

```text
summary_md/experiments/YYYY-M-D/exp_YYYYMMDD_001_short_name.md
```

### Experiment Planning Readability

For non-trivial research experiments, do not provide only a checklist. The user
needs to understand why each step exists and how the result will affect the
research direction.

When the user asks for a plan, asks to review before execution, or when the
proposed experiment/code change is substantial, first produce an experiment
design brief and stop for review unless the user has explicitly asked to
execute immediately.

The design brief should include:

1. Mermaid flowchart:
   - show the current problem, hypothesis, minimal test, decision branch, and
     next action after success or failure
2. Experiment one-pager:
   - research question
   - why this experiment is needed now
   - hypothesis
   - minimal test
   - decision rule
   - cost and risk
   - expected code touches
3. Assumption / decision table:
   - what assumption each step tests
   - what to do if it is true
   - what to do if it is false
4. Code impact map:
   - files to edit
   - reason for editing each file
   - expected size of the change
   - risk to existing behavior
   - files that should not be touched

Prefer this structure over a long linear plan. It should let the user catch up
on the experimental logic without reading code or old chat history.

Example flow:

```mermaid
flowchart TD
  A[Current weakness] --> B[Hypothesis]
  B --> C[Minimal experiment]
  C --> D{Decision rule met?}
  D -->|yes| E[Scale matrix or integrate]
  D -->|no| F[Record negative result]
  E --> G[Experiment card]
  F --> G
```

### Code Change Review Packet

Large code diffs are hard to audit by reading from top to bottom. For any
multi-file or substantial implementation, provide a short review packet after
the change.

The review packet should include:

- behavior added or changed
- files changed and why
- key function signatures or CLI flags
- output schema changes
- tests run and result
- known limitations
- follow-up risks

Keep implementation patches bounded:

- prefer at most 2-3 edited files per step
- prefer small, reviewable patches over broad rewrites
- if a change is likely to exceed about 200 lines of core logic or touches many
  modules, present the code impact map before editing
- if a new script is necessary, explain why existing scripts cannot be
  extended

When a code area becomes important and hard to inspect, create or update a code
map under:

```text
summary_md/code_maps/
```

Code maps should summarize what a module does, its core data types, main flow,
extension points, and known hazards. They are for human catch-up and should not
replace tests or docstrings.

When a research direction changes, create a decision record under:

```text
summary_md/decisions/
```

Decision records should state the context, options, chosen direction, why it was
chosen, and consequences. Use them to avoid re-litigating the same design
choice across future conversations.

Experiment card template:

```markdown
# exp_YYYYMMDD_001_short_name

## Purpose

What question this experiment answers.

## Hypothesis

Expected result before running.

## Setup

- Device:
- CUDA / torch:
- Weights:
- Weight class map:
- Dataset:
- GT class:
- Pred class:
- Degradation:
- Max images:

## Command

```bash
...
```

## Output

```text
outputs/...
```

## Key Metrics

| Action | F1 | Recall | Small Recall | Payload Bytes | Latency ms | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| B0 | | | | | | |
| B1 | | | | | | |
| B2 | | | | | | |
| B3 | | | | | | |

## Interpretation

What changed and why it matters.

## Failed Attempts / Caveats

Record wrong class IDs, CPU-only runs, CUDA sandbox issues, empty outputs, or
other failures that should not be repeated.

## Decision

Accepted / rejected / pending.

## Next Actions

- [ ] ...
```

---

## 9. Conversation and Handoff Recording

Long Codex conversations must not remain only in chat.

Create or update tracked notes when a conversation:

- changes the research direction
- fixes an environment issue
- establishes a reusable command
- produces a validated smoke/full result
- rejects an idea after evidence
- changes class mapping, dataset, weights, or output conventions

Use:

```text
summary_md/codex_notes/YYYYMMDD_topic.md
```

Template:

```markdown
# Topic

## Why This Note Exists

How future conversations should use this note.

## Background

Short project context.

## Confirmed Conclusions

Only confirmed facts.

## Effective Commands

```bash
...
```

## Failed Attempts

What failed and why.

## Files / Outputs

```text
...
```

## Current State

What works now.

## Next Actions

- [ ] ...
```

Maintain a rolling handoff file when the project is moving quickly:

```text
summary_md/current_status.md
```

At the end of a substantial session, update it with:

- latest research focus
- changed files
- commands run
- outputs created
- verified results
- failed attempts
- exact next command to run

This file is the first place future Codex sessions should inspect after
`README.md`.

---

## 10. Coding and Script Rules

Prefer extending existing scripts over creating script variants.

Avoid names such as:

```text
xxx_v2.py
xxx_final.py
xxx_fixed.py
xxx_new.py
```

Current stable scripts include:

- `scripts/run_backend_review_experiment.py`
- `scripts/eval_phase2_scale_aware_gt.py`
- `scripts/build_task_aware_representation_report.py`
- `scripts/run_swarm_selection_scenario.py`
- `scripts/build_swarm_performance_bank.py`
- `scripts/run_phase2_execution_suite.py`

If a new script is necessary, explain:

- why existing scripts cannot be extended
- where the new script belongs
- how it will be reused
- how it will be tested
- which summary note documents it

Stable reusable logic belongs in `src/`.

Temporary exploration should be avoided. If it is needed, keep it out of the
main source path and promote only after it is cleaned, parameterized, and
documented.

When modifying code:

- preserve CLI reproducibility
- keep output CSV schemas stable when possible
- add tests for shared logic changes
- avoid unrelated refactors
- never revert user changes unless explicitly requested

---

## 11. Output and Cleanup Rules

Never delete or overwrite datasets, weights, payload banks, or experiment
outputs unless the user explicitly asks.

When running new experiments:

- use a new output directory
- include scenario, weight tag, and image count in the directory name
- do not reuse `outputs/backend_review/mixed` for multiple incompatible runs
- keep smoke outputs under `outputs/backend_review_smoke/`
- keep formal outputs under `outputs/backend_review/`

If an output was produced with wrong class IDs, wrong weights, CPU instead of
CUDA, or another invalid setup, do not silently delete it. Record it as a failed
attempt in the relevant note or experiment card.

---

## 12. Git and Artifact Rules

Git should track:

```text
src/
scripts/
configs/
tests/
summary_md/
README.md
AGENTS.md
.gitignore
```

Git should not track:

```text
data/
weights/
outputs/
runs/
review_drafts/
*.pt
*.pth
*.onnx
*.engine
__pycache__/
```

Do not expose:

- API keys
- tokens
- SSH keys
- `~/.codex/auth.json`
- private credentials
- large raw datasets
- model weights unless the user explicitly wants them committed elsewhere

---

## 13. Response Style for Future Agents

For non-trivial tasks:

1. State what context you are reading.
2. State the planned edits or commands.
3. Run the smallest useful verification first.
4. Summarize results with file paths and key metrics.
5. Update tracked notes when the result is reusable.

For experiment requests, final answers should include:

- exact command run or command to run next
- output directory
- key metric table
- whether CUDA or CPU was used
- whether class mapping was verified
- failures or caveats

Do not leave the user with only a terminal log. Convert important logs into a
short, reusable summary.

---

## 14. Communication Style: Explain Concepts with Everyday Analogies

When the user asks to explain concepts (e.g., ridge regression, calibration
set, soft budget, seed, false trigger), use plain, life-like analogies without
losing technical precision:

- **Prefer concrete analogies**: e.g., calibration set = 「对着镜子练，测试集才是
  真正上台考试」; ridge regularisation = 「在证据不足时宁愿说不知道，不瞎猜」;
  soft budget drift = 「在家里掐好的预算，出门就花超了」.
- **Pair analogy with equation**: give the intuitive analogy first, then the
  precise formula or definition. This keeps the answer accessible but not
  hand-wavy.
- **Use diagrams when structure helps**: Mermaid flowcharts with `neutral`
  theme for dark VS Code backgrounds.
- **Record reusable explanations** in `EXPERIMENT_CONCEPTS.md` so future
  conversations can refer to them instead of re-explaining.
- **Never sacrifice accuracy**: the analogy should map exactly to the
  mathematical or experimental reality. If no good analogy exists, explain
  directly.

This style is especially important for this project because the experiment
design is concept-heavy (budgeted prediction, false-trigger constraints,
latent features, calibration sets) and the user reviews design logic
interactively.
