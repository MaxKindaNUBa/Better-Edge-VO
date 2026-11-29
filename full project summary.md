# Full Project Summary: Better Edge VO

**Course:** AM5011 Virtual Reality Engineering
**Author:** K. Chandran
**Period covered:** proposal (before 7 Oct 2026) to project close (29 Nov 2026)
**Status:** finished. No further work is planned.

This document records the whole project from the first proposal to the final state of the code. It covers what was planned, what was built, what went wrong, how each problem was found and fixed, and how the results changed over time.

Sources:
- the presentation decks in `VR eng ppt-3.pdf` (proposal, Review 1, Review 2);
- the planning documents `papers/project_objectives.md` and `papers/pipeline_flowchart.md`;
- the git history (3 commits);
- the benchmark and speed result files in `results/`;
- the working notes and chat sessions from the whole period.

---

## Contents

1. [The project in one page](#1-the-project-in-one-page)
2. [Timeline at a glance](#2-timeline-at-a-glance)
3. [Phase 0: Proposal (replicate DTVO)](#3-phase-0-proposal-replicate-dtvo)
4. [Phase 1: Review 1 (7 Oct)](#4-phase-1-review-1-7-oct)
5. [Phase 2: Scope revision (12–16 Oct)](#5-phase-2-scope-revision-1216-oct)
6. [Phase 3: The plain DTVO reimplementation (13–19 Oct)](#6-phase-3-the-plain-dtvo-reimplementation-1319-oct)
7. [Phase 4: Moving-object detection module (15–17 Oct)](#7-phase-4-moving-object-detection-module-1517-oct)
8. [Phase 5: Masked DTVO and the first blow-ups (19–20 Oct)](#8-phase-5-masked-dtvo-and-the-first-blow-ups-1920-oct)
9. [Phase 6: Review 2 preparation (2 Nov)](#9-phase-6-review-2-preparation-2-nov)
10. [Phase 7: Diagnosis, occlusion fix, depth motion check (6 Nov)](#10-phase-7-diagnosis-occlusion-fix-depth-motion-check-6-nov)
11. [Phase 8: Repeatable benchmark and the tiered fix plan (7 Nov)](#11-phase-8-repeatable-benchmark-and-the-tiered-fix-plan-7-nov)
12. [Phase 9: Accuracy push and the best configuration (27–28 Nov)](#12-phase-9-accuracy-push-and-the-best-configuration-2728-nov)
13. [Phase 10: Speed, from 4 fps to 30 fps on a CPU (28 Nov)](#13-phase-10-speed-from-4-fps-to-30-fps-on-a-cpu-28-nov)
14. [Final results](#14-final-results)
15. [Every fix tried: kept or rejected](#15-every-fix-tried-kept-or-rejected)
16. [Bugs found and lessons learned](#16-bugs-found-and-lessons-learned)
17. [Promised deliverables vs what was delivered](#17-promised-deliverables-vs-what-was-delivered)
18. [Known limitations and future work](#18-known-limitations-and-future-work)
19. [Code map, how to run, and how results were checked](#19-code-map-how-to-run-and-how-results-were-checked)
20. [Where everything is stored](#20-where-everything-is-stored)

---

## 1. The project in one page

**Goal.** Build an edge-based RGB-D visual odometry (VO) system that keeps estimating the camera's motion accurately when people and objects move in front of the camera. It is built on DTVO (Yan et al. 2022, *Robust and efficient edge-based visual odometry*).

**Why this is a problem.** DTVO, and every edge VO before it, assumes a static world. A walking person produces strong edges. The tracker then aligns to the person instead of the room, and the estimated path drifts by metres.

**What was built:**
1. A from-scratch reimplementation of DTVO (RGB-D mode).
2. A moving-object detector (YOLO segmentation) with a "how likely is this to move" score per class.
3. An edge mask: the edges of likely movers are removed before tracking. A depth-based check then decides whether each object is actually moving.
4. Tracker improvements: orientation-aware distance maps, joint edge + depth alignment, and evenly spread edge selection.
5. A C++ core and a multi-process pipeline, so the whole system runs live at 25–30+ fps on a CPU with no GPU.

**Final pipeline:**

```
 RGB-D frame
    │
    ├──► adaptive Canny edges ──────────────────────────────────────┐
    │                                                               │
    ├──► YOLO11 segmentation ──► class prior P(moving)              │
    │         │                                                     │
    │         ▼                                                     │
    │    cut the object out using depth (tighter than the network)  │
    │         │                                                     │
    │         ▼                                                     ▼
    │    depth motion check ──► P(moving) per tracked object ──► remove edges of movers
    │    (warp old depth with the camera pose; big changes = moving)  │
    │                                                                 ▼
    │                                          8-direction distance-transform maps
    │                                                                 │
    └──► depth surfaces ────────────────────────────────┐             │
                                                        ▼             ▼
                                   pose tracking: edge distance + depth ICP (one solve)
                                                        │
                                                        ▼
                         keyframe guards + speed limit ──► sliding-window optimisation
                                                        │
                                                        ▼
                                                  camera pose
```

**Headline results** (12-sequence benchmark, ATE RMSE: the average distance between the estimated and true camera path; lower is better):

| | Plain DTVO (paper method) | Masked DTVO at Review 2 stage (R3) | **Final masked DTVO (Python)** | **Final masked DTVO (C++)** |
|---|---|---|---|---|
| Median ATE over 12 sequences | 36.8 cm | 8.9 cm | **4.2 cm** | **4.5 cm** |
| Error vs R3 (geometric mean) | +115 % | 0 % | **−53 %** | **−47.5 %** |
| Sequences better than plain DTVO | – | 7 / 12 | **12 / 12** | **11 / 12** |
| Frames where tracking was lost | 5.4 % | 6.5 % | **0.9 %** | 1.3 % |
| Speed, one run on its own, CPU | ~5–6 fps | ~6 fps | 3.8 → 7.0 fps | **29–33 fps live, YOLO included** |

- **Dynamic scenes:** examples of the change from plain DTVO to the final version are bonn_crowd 1.01 m → 4.5 cm, walking_halfsphere 0.68 m → 5.8–8.5 cm, and bonn_balloon 0.50 m → 3.4 cm.
- **Static scenes:** no longer hurt by masking. fr1_desk went from 7.8 cm (plain) to 2.6–2.7 cm.

---

## 2. Timeline at a glance

```
 ~early Oct   Proposal deck: "replicate DTVO" (monocular + RGB-D, ablation, fps study)
     │
 7 Oct        REVIEW 1: literature, research gap (moving objects), architecture,
     │        datasets downloaded, early RGB-D edge demo
     │
 12–13 Oct    Scope revised: measure and raise the "dynamic edge ratio" edge VO survives;
     │        depth used to refine object outlines; pipeline flowchart written
     │
 13–16 Oct    Plain DTVO reimplemented in Python (tracking, 5 edge types, 4 hypotheses,
     │        window optimisation); dataset picker GUI
     │
 15–17 Oct    Detection module: 3 YOLO modes on 38 sequences; COCO YOLO11s-seg chosen
     │
 19–20 Oct    Masked DTVO: big wins on Bonn, but blow-ups on walking scenes
     │        → keyframe guards → speed limit                  [commit 62efc92, 20 Oct]
     │
 2 Nov        Review 2 material: videos, DT figures, slide text, demo runs
     │                                                         [commit ae95389, 6 Nov]
 REVIEW 2     "Masked DTVO works, but error grows when keyframes keep too few edges"
     │
 6 Nov        Diagnosis (per-frame jitter), occlusion fix, depth motion check,
     │        discovery that single runs vary by ±40 %, literature survey (A/B/C fixes)
     │
 7 Nov        Detection cache (repeatable runs), 12-sequence benchmark, R0–R4 references,
     │        Tier 1 (8-direction maps won), Tier 2 partly run, then the chain stopped
     │
 27 Nov       Status review; sitting failure analysed; plain-vs-masked selection tried;
     │        new research → depth ICP (#1) + grid edge selection (#5)
     │        → E15 = best configuration (−53 % vs R3, beats plain on 12/12)
     │
 28 Nov       E15 made the default                            [commit 60ed440, 28 Nov]
     │        Speed work: exact Python speed-ups (×1.9) → C++ core (26–30 fps cached)
     │        → small/INT8 detector on CPU → multi-process front end + C++ DT rewrite
     │        → 29–33 fps live on CPU; three timing bugs found and fixed
     │
 29 Nov       C++ benchmark re-run (−47.5 % vs R3); project closed
```

---

## 3. Phase 0: Proposal (replicate DTVO)

The first deck (pages 1–4 of the PDF) proposed a **replication of DTVO**. Its deliverables were:

- **Core tracking:**
  - Canny edges plus a distance-transform (DT) map.
  - The error measure is how far each projected edge lands from the nearest edge, read from the DT map instead of from pixel intensity, so tracking is robust to lighting changes.
- **Weighted edge alignment:** 5 classes of edge pixel, with weights that shift from dominant to minor edge groups over a coarse-to-fine pyramid.
- **Local mapping:** a sliding window that jointly optimises edge depths and keyframe poses.
- **Monocular and RGB-D modes:** random-depth start for a camera-only setup, and sensor depth for RGB-D.
- **Evaluation:** ATE and RPE on TUM RGB-D against ORB-SLAM2 and DSO.
- **Ablation and efficiency study:** with and without weighted alignment, and real-time fps.

The timeline slide ran: foundations, then core tracking, weighted alignment, local mapping, monocular initialisation, RGB-D extension, and finally evaluation and write-up.

---

## 4. Phase 1: Review 1 (7 Oct)

The Review 1 deck turned the plain replication into a research question.

**Literature reviewed:**

| Method | Type | Key point |
|---|---|---|
| DTVO (2022) | edge VO | 2-D distance maps, geometry only, immune to lighting changes, ~70 fps in C++ |
| EdgeVO (2023) | edge VO | discards ~80 % of edge pixels by an information score |
| EEDVO (2016) | edge VO | adds pixel colour to edge distance maps; fragile under lighting changes |
| DynaSLAM (2018) | point-based SLAM | deep-learning masks erase moving people and their features |

**Research gap stated:**
- Edge VO methods (EdgeVO, EEDVO) explicitly assume a static scene.
- DTVO's Huber loss copes only with *small* moving objects.
- No edge VO filters out moving obstacles that cover a large share of the image.
- Summary: there was no VO that works in real time, in poorly textured scenes, with moving objects in view.

**Architecture slide:**

```
 camera feed ─► edge detection ──────────────┐
             └► moving-obstacle sensing ─────┴─► filter moving edges ─► DT engine ─► sliding-window tracking
```

**Progress shown:**
- All datasets were downloaded: TUM RGB-D, Bonn RGB-D Dynamic, and TartanAir (planned).
- A "hybrid RGB-D bilateral edge detection" was described as an implementation of Choi et al., IROS 2013.

  Later check (2 Nov): `scripts/process_video.py` actually computes *Canny AND dilated depth-Canny*, which is not Choi 2013. The final VO uses adaptive Canny on the colour image, and depth is used to refine object outlines instead.

**Next steps listed:**
- a model that detects large moving obstacles and filters them out;
- the distance-transform implementation;
- live camera tracking;
- tuning and ablation.

---

## 5. Phase 2: Scope revision (12–16 Oct)

After Review 1, the scope was rewritten in `papers/project_objectives.md` (12 Oct).

**Why the claim changed.** "Works when the majority of the frame is moving" cannot be achieved. If everything in view moves, camera motion cannot be observed from vision alone. The goal became measurable instead: **find the dynamic edge ratio X that edge VO tolerates, and raise it.**

- **X** = (edge pixels on moving objects) / (all edge pixels).
- X is defined on edges because edge VO only sees edges. A person in a striped shirt covering 20 % of the image can carry 50 % of the edges.

**Objectives:**

| # | Objective |
|---|---|
| O1 | Working baseline RGB-D edge VO (DTVO) |
| O2 | Measure how the baseline fails as X grows (TUM walking/sitting, Bonn crowd/person/box) |
| O3 | Dynamic-edge filter part 1: segmentation prior (pretrained YOLO-seg, no training data needed) |
| O4 | Dynamic-edge filter part 2: geometric motion check (the core contribution) |
| O5 | Semi-synthetic X sweep (sprites pasted into static sequences) |
| O6 / O7 | Health monitor, ablation, window optimisation as a stretch goal |

**Other decisions:**
- TartanAir was dropped. Low-texture scenes with moving objects have no public dataset.
- RESLAM was kept as a fallback backbone.

**User clarification (13 Oct).** Depth should be used to refine the detected object's outline, and then *all* edges inside it are removed. The agreed method is "box 3" of the pipeline flowchart:

```
 detector box ─► widen the box a little
              ─► find the object's distance (histogram peak of depth inside the network mask)
              ─► keep pixels within a depth band around it (Kinect noise model)
              ─► keep the connected parts touching the object's core
              ─► fill holes, close gaps, add a 3–5 px margin
              ─► fallback to the network mask when depth is missing
```

`papers/pipeline_flowchart.md` documents the full 10-box per-frame flow:
1. prepare inputs;
2. edges;
3. depth cut-out;
4. edge association;
5–6. masks applied to the current frame and to the keyframe;
7. tracking;
8. per-object motion check;
9–10. health and window.

**VR-course grounding.** LaValle, *Virtual Reality*:
- ch. 6.2, distinguishing object motion from observer motion;
- ch. 6.4, Bayesian cue combination.

Together these motivated a per-object P(moving) fused from several cues: class prior, depth change and history.

**Evidence that motivated the work** (plain DTVO, mid-October): walking_xyz ATE 1.48 m and bonn_crowd 1.29 m, against 0.01–0.13 m on static sequences.

---

## 6. Phase 3: The plain DTVO reimplementation (13–19 Oct)

On 13 Oct the dynamic-object part was set aside and the whole DTVO paper was implemented on all edges. The request included x/y/rotation plots against ground truth, RMSE, and a Tk dataset-picker GUI.

**Implemented (Python, `src/dtvo/`):**

| Part | Content |
|---|---|
| `tracking.py` | DT maps per pyramid level; the paper's 5 edge-pixel types (Fig. 5) and their weights (Eq. 8); coarse-to-fine Levenberg–Marquardt with Huber weights; 4 motion hypotheses (constant velocity / none / half / double) |
| `local_mapping.py` | depth propagation; sliding-window LM with Schur complement; marginalisation of the oldest keyframe |
| `system.py` | the `DTVO` class: keyframe decisions, lost-frame handling |
| `evaluation.py` | ATE, RPE, rotation RMSE, alignment to ground truth |
| `se3.py` | pose maths |
| `src/common/` | dataset loader, Tk multi-select picker, preprocessing, adaptive Canny edges, run folders |

**Deliberate deviations from the paper** (documented in code):
- RGB-D only: sensor depth instead of random-depth monocular initialisation.
- Fixed intrinsics.
- Sequential, not threaded.
- Sensor depth used as a prior in the window optimisation.
- The oldest keyframe in the window is fixed for gauge.
- A lost-frame guard and hypothesis retry were added.

**Lessons from this phase:**
- Rotation matrices must be re-orthonormalised. Without it, drift blew up tracking.
- Using foreground depth for depth-jump edges, and filtering to smooth-depth-only edges, both *hurt* accuracy.
- Bonn ground truth is given for the marker frame, not the camera frame.
- DTVO uses Canny min_high = 25 (the edge demo keeps 60).

**Run folders (19 Oct).** All runners take several sequences and write `results/<date>_<time>_<script>/` with `run_info.json`, `log.txt` and one subfolder per sequence.

---

## 7. Phase 4: Moving-object detection module (15–17 Oct)

**Hardware at the time:** RTX 4060 Laptop GPU (8 GB), Intel i7-13650HX, conda env `312ml` (torch 2.10, ultralytics 8.4).

**Built in `src/detection/`:**
- `detector.py` has three modes:
  - `coco`: YOLO11s-seg;
  - `yoloe_text`: YOLOE-11s-seg with a text prompt list;
  - `yoloe_pf`: YOLOE prompt-free, ~4,600 built-in names.

  It also has its own IoU/Hungarian tracker, because Ultralytics' tracker gave no IDs for YOLOE.
- `priors.py`: a hand-written P(moving) per class. People 0.8, worn items 0.7, flying toys 0.6, movable furniture 0.3, default 0.01; "suspect" means ≥ 0.3.
- `object_mask.py`: box 3, the depth cut-out (only suspects refined).
- `associate.py`: box 4, which assigns each edge pixel to an object (highest prior wins).
- `visualise.py`.

**Full run: 38 sequences, all 3 modes (17 Oct):**

| Mode | Edges flagged "might move", static scenes (all false alarms) | Same, dynamic scenes | Time per frame (GPU) |
|---|---|---|---|
| **COCO YOLO11s-seg** | **4.8 %** | 26 % | 9.6 ms |
| YOLOE text prompt | 10.5 % | 31 % | 9.8 ms |
| YOLOE prompt-free | 15.5 % | 32 % | 14.4 ms |

**Findings:**
- YOLOE text prompt misses people intermittently: it covers ~9 % of edges on people, against 13 % for COCO.
- YOLOE prompt-free hallucinates worn items on blank walls ("veil", "bathrobe"). That flags 12–22 % of edges on structure_notexture. It also names people as occupations or clothing ("researcher", "polo shirt").
- On Bonn, parked chairs and doors (P = 0.3) carry 10–30 % of edges, often more than the people. Parked lab robots get labelled truck, forklift or cart. **A class prior alone over-flags**, which is why the motion check (step 8) was needed.
- COCO has no balloon class (sometimes "sports ball") and no box class. Balloons are textureless and carry < 5 % of edges.
- Bonn static's official zip has only 10,000 of 10,908 depth images. The loader now drops pairs with missing files.

**Decision: COCO YOLO11s-seg.**
- It has the fewest false alarms in static scenes.
- It detects people reliably and steadily.
- 80 fixed classes are fully covered by the prior table.

The YOLOE modes remain available through `--mode`.

---

## 8. Phase 5: Masked DTVO and the first blow-ups (19–20 Oct)

**Built:** `src/run_masked_dtvo.py`.
- The edges of suspect objects (prior ≥ 0.3) are removed before DTVO, through the hook `DTVO.process(raw, edge_filter)`.
- Plain DTVO runs alongside on the same frames for comparison.
- Outputs: a video of edges and segmentation with the live x-y path; x/y/z and roll/pitch/yaw plots; detection CSVs.

**Smoke test** (bonn_balloon, 150 frames): masked 2.2 cm vs plain 10.9 cm (−80 %). About 42 % of edges were masked, mostly chairs and the person.

**First full run (19 Oct):**
- balloon −93 %.
- crowd, crowd2 and walking_* got *worse* than plain; walking_xyz reached 1,920 m.

**Diagnosis 1 (weak keyframes).** Almost all jumps over 10 cm happened at keyframes.
- The window optimisation slid weak keyframes, those left with few edges after masking, by metres.
- A forced re-anchor after 5 lost frames used an unreliable tracked pose.

**Fix 1: keyframe guards.**
- A keyframe must have ≥ 1,000 edge pixels with depth, ≥ 80 at the coarsest level, and edges in ≥ 2 image quadrants. Unmasked frames never drop below about 1,600.
- **Edge budget:** when too few edges remain, masked objects are given back lowest-prior first, but never people (prior ≥ 0.7).
- A refused keyframe keeps the old one.
- A window step that moves a keyframe by more than 10 cm or 10° is undone.

Result: walking_xyz over 150 frames went to 0.33 m masked vs 0.40 m plain. The full run still blew up (walking_xyz 366 m).

**Diagnosis 2 (degenerate tracking).** The pose was pushed hundreds of metres away while reporting 100 % "matched" edges: the scene was pushed far away and the points collapsed onto one edge.
- The lost check only tested jumps when the match ratio was below 0.6.
- Coasting copied a bad velocity forward.
- The ground truth of all 39 sequences shows the camera never moves more than 3.3 cm or 6.5° per frame.

**Fix 2: speed limit.**
- A pose implying more than 5 cm / 8° per frame (1.5 m/s, 240°/s) relative to the last trusted pose counts as lost, whatever the match ratio.
- The coasting velocity is capped and damped (×0.8).

Result: walking_xyz frames 0–229 gave 0.19 m masked vs 0.38 m plain.

**Results with all guards** (run `2026-10-20_22-21-2x`, live GPU detection):

| Sequence | Masked | Plain | Change |
|---|---|---|---|
| bonn_balloon | 11.1 cm | 50.2 cm | −78 % |
| bonn_crowd | 15.8 cm | 105.8 cm | −85 % |
| bonn_crowd2 | 54.2 cm | 250.0 cm | −78 % |
| bonn_crowd3 | 30.0 cm | 58.1 cm | −48 % |
| bonn_person_tracking2 | 7.7 cm | 74.8 cm | −90 % |
| walking_xyz | 45.7 cm | 92.3 cm | −51 % |
| walking_static | 12.8 cm | 39.7 cm | −68 % |
| walking_halfsphere | 34.9 cm | 54.1 cm | −36 % |
| walking_rpy | 114 cm | 64.3 cm | **+78 % (worse)** |
| sitting_xyz | 24.9 cm | 5.2 cm | **+375 % (worse)** |

The guards apply to plain DTVO too (they are defaults); `--no-guard` turns them off for ablation.

**Commit `62efc92` (20 Oct): "Initial commit: DTVO reimplementation with moving-object edge masking"** (35 files, ~4,900 lines).

---

## 9. Phase 6: Review 2 preparation (2 Nov)

**Repository vs slides check.** The DT engine, tracking, window, detection model and filtering were all done. Still open:
- monocular mode;
- ORB-SLAM2/DSO comparison;
- full ablation table;
- motion check.

**Material produced for the review:**
- **Plain DTVO videos and plots** (`results/2026-11-02_17-37-08_run_dtvo/`):

  | | fr1_desk (static) | walking_xyz (2 people walking) |
  |---|---|---|
  | ATE RMSE | **8.0 cm** | **96.1 cm** (12× worse) |
  | Rotation RMSE | 3.9° | 18.2° |
  | RPE per second | 3.0 cm, 2.0° | 32 cm, 6.9° |
  | Lost frames | 1 / 554 | 156 / 827 |

- **Distance-transform figures** (`results/figures/distance_transform_synthetic.png`, `distance_transform_real.png`). With the right pose the projected points land on edges (cost 0); shifted 6 px right and 4 px down, the cost is 179.
- **Moving-edges video** (`output_videos/moving_edges_freiburg3_walking_xyz.mp4`, made by `src/demo_moving_edges.py`):
  - 15 % of edges on people on average, 46 % at most;
  - 87 % of frames contain a person.
- **Slide text** for the DTVO section, the keyframe explanation (when and how a keyframe is made, with the added guards), and the reason for choosing COCO.
- **Demo run chosen:** bonn_crowd from `2026-10-20_22-21-23` (15.8 cm vs 105.8 cm; yaw error 67° → 3°).

**Review 2 content** (PDF pages 15–23):
- plain DTVO explained;
- plain DTVO working on static scenes and failing with people;
- segmentation model comparison;
- edge masking;
- masked DTVO working;
- **"Masked DTVO problems: prediction RMSE increases a lot as the number of edges in each keyframe drops"**. That is where the presentations ended.

**Commit `ae95389` (6 Nov): "masked dtvo and plain dtvo implementation over"**. It added the speed limit, the moving-edges demo and the Review 2 deck.

---

## 10. Phase 7: Diagnosis, occlusion fix, depth motion check (6 Nov)

### 10.1 What was really causing the error

Each frame-to-frame motion estimate was compared with ground truth:

```
                         estimated step   true step   correlation with ground truth
 fr1_desk (plain)            1.73 cm        1.62 cm        ~0.9    ← tracker works
 walking_xyz (masked)        1.52 cm        0.78 cm        0.13–0.22
 sitting_xyz (masked)        1.39 cm        0.47 cm        0.15–0.30
 sitting_xyz (plain)         0.87 cm        0.47 cm        0.40–0.57
```

The masked tracker's per-frame motion was mostly noise, and 16–33 % of frames were coasting.

### 10.2 The "second sensor" idea

The user proposed working out motion geometrically from the known camera specs and fusing that with masked DTVO. The response:
- The intrinsics are already used. Geometry from the same images *is* VO, so its errors are correlated with the edge tracker's.
- The datasets have no IMU: fr3 `accelerometer.txt` holds only a header, and Bonn has none.
- A second estimator only helps if it uses different information, such as depth ICP or ORB + RANSAC. It should be fused inside the solve or used as a fallback, not by averaging final poses.

### 10.3 Occlusion fix (mask asymmetry)

- **Hypothesis:** the mask removed edges only from the *current* frame. Keyframe points behind the person were then pulled toward wrong edges.
- **Fix:** each DT map records the removed region (+4 px). Keyframe points that project there are excluded from tracking and from the window optimisation. Flag: `--no-occlusion`.

**Results:**

| Sequence | Masked + fix | Masked, no fix | Plain |
|---|---|---|---|
| bonn_balloon | **0.033** | 0.066 | 0.411 |
| walking_xyz | **0.223** | 0.452 | 1.051 |
| bonn_crowd | 0.202 | **0.175** | 0.952 |
| walking_rpy | 0.447 | **0.345** | 0.786 |
| sitting_xyz | 0.399 | 0.322 | **0.051** |

- Rotation error improved on 4 of 5 sequences (walking_xyz 14.4° → 4.5°).
- The per-frame jitter was unchanged, so the asymmetry was **not** the main cause.

### 10.4 Why not centimetre-level like SLAM papers?

| Reason | Explanation |
|---|---|
| The tracker's floor is high | Plain DTVO reached 8 cm even on static fr1_desk (ORB-SLAM2: ~1.6 cm). |
| No map, loop closure or relocalisation | SLAM systems correct drift when views repeat; this VO only accumulates it, and coasts when lost. |
| No geometric outlier check | Feature methods have RANSAC. DT alignment has no correspondences, so surviving moving edges pull the pose. |
| Edges sit on depth discontinuities | That is where Kinect depth is noisiest. |
| Mask policy | Every person was masked, including still ones. |

Recommended framing for the project: compare the *same backbone* with and without masking, not against SLAM papers' absolute numbers.

### 10.5 Depth motion check (step 8 of the flowchart)

The user proposed two pipelines, one from depth and one from RGB edges, and using depth to detect big moving objects. The second idea was built first.

```
 depth of ~5 frames back ──warp with estimated camera poses──► "what depth should look like now"
                                                                         │
 current depth ─────────────────────────────────────────────► compare: |dz| > max(6 cm, 6σ Kinect)
                                                                         │
                                         remove thin lines (pose error shows only on depth edges)
                                                                         │
       per tracked object: log-odds starts at class prior; +2.5 if moved, −1 if still (clip −3..6)
       moving areas that no detection covers → "depth blob" masked with prior 0.6
                                                                         │
                     re-track the frame if the verdict changes the mask by ≥ 300 edges
```

- **Code:** `src/detection/motion_check.py` (`MotionCheck`).
- **Integration:** `MovingObjectMask.__call__ / motion_update / commit`.
- **Flags:** `--no-motion`, `--no-blobs`.

| Sequence | Plain | Class mask only | + occlusion | **+ motion check** |
|---|---|---|---|---|
| sitting_xyz | 0.051 | 0.322 | 0.399 | **0.130** |
| bonn_balloon | 0.411 | 0.066 | 0.033 | **0.031** |
| walking_rpy | 0.786 | 0.345 | 0.447 | 0.422 |
| walking_xyz | 1.051 | 0.452 | 0.223 | 0.315 / repeat **0.458** |
| bonn_crowd | 0.952 | 0.175 | 0.202 | 0.239 |

The decisions looked right:
- In sitting_xyz, people were masked in only 7 % of frames, so seated people got their edges back.
- In bonn_crowd, people were masked in 99 % of frames.

**Key discovery: runs were not repeatable.** Repeating walking_xyz with identical settings gave 0.315 m and then 0.458 m, so single runs varied by about **±40 %**, not 10 %. GPU detection is slightly nondeterministic, and the tracker amplifies small mask differences. All earlier single-run A/B comparisons on walking sequences, including the occlusion fix there, were inconclusive.

### 10.6 Literature survey of what to branch into

The fixes were grouped by the weak spot they target:

| Group | Fixes |
|---|---|
| **A: make the tracker itself better** | A1a orientation-aware distance field (Canny-VO); A1b Student-t weights (Kerl et al.); A2 appearance check (EdgeVO); A3 joint edge + point-to-plane ICP; A4 occluding/occluded depth edges (Choi et al.); A5 learned edges (REVO) |
| **B: better moving-object handling** | B6 soft per-point static weights (Li & Lee, RA-L 2017, the closest prior work); B7 joint segmentation + odometry loop (StaticFusion, ReFusion); B8 optical-flow cue; B9 mask propagation over missed detections (DOT, CFP-SLAM); B10 SAM2 / panoptic masks |
| **C: system level** | C11 loop closure + relocalisation (RESLAM); C12 learned SLAM as baselines (DROID-SLAM, MegaSaM, MonST3R) |

---

## 11. Phase 8: Repeatable benchmark and the tiered fix plan (7 Nov)

**User's plan:**
- Drop the C-type fixes and focus on A and B.
- Test from low effort to high, every fix benchmarked against the others.
- Use no new models.
- Report every run as **% vs one chosen benchmark**, without accept/reject thresholds.
- Use a fixed subset of static and dynamic sequences rather than all 39.

**Infrastructure built:**
- **Detection cache:**
  - `src/build_detection_cache.py` and `src/detection/cache.py` (`CachedDetector`) run YOLO once per sequence and replay the stored masks.
  - Two runs of the same config are now byte-identical (verified with R3 vs R3_repeat).
  - Priors are stored as float64: float32 turned 0.7 into 0.69999, which broke the edge budget.
- **`src/run_benchmark.py`:**
  - a registry of named configs;
  - 3 parallel jobs with pinned BLAS threads;
  - resumable;
  - writes `results/bench/{leaderboard,groups}.csv`, `tiers.json` and `runs/`;
  - picks each tier's champion by geometric-mean ATE.
- **The fixed 12-sequence benchmark (BENCH):**

  | Group | Sequences |
  |---|---|
  | static | fr1_desk, fr3_structure_notexture_far, fr3_long_office_household |
  | low_dynamic | fr3_sitting_xyz, fr3_sitting_halfsphere |
  | people_tum | fr3_walking_xyz, fr3_walking_halfsphere |
  | people_bonn | bonn_crowd, bonn_person_tracking |
  | objects_bonn | bonn_balloon, bonn_moving_obstructing_box, bonn_removing_nonobstructing_box |

**Reference results (ATE in m; R3 = benchmark):**

| Sequence | R0 plain | R1 prior only | R2 + occlusion | **R3 + motion check** | R4 no blobs |
|---|---|---|---|---|---|
| fr1_desk | **0.078** | 0.143 | 0.080 | 0.183 | 0.155 |
| notexture_far | 0.016 | 0.016 | 0.016 | 0.016 | 0.016 |
| long_office | **0.048** | 0.232 | 0.216 | 0.049 | 0.049 |
| sitting_xyz | **0.032** | 0.360 | 0.264 | 0.155 | 0.235 |
| sitting_halfsphere | **0.178** | 1.372 | 1.052 | 1.297 | 1.104 |
| walking_xyz | 1.066 | 0.279 | **0.214** | 0.536 | 0.384 |
| walking_halfsphere | 0.682 | 0.374 | 0.494 | 0.408 | **0.347** |
| bonn_crowd | 1.011 | 0.211 | 0.078 | **0.035** | 0.113 |
| person_tracking | 0.519 | **0.049** | 0.050 | 0.055 | 0.051 |
| balloon | 0.501 | 0.033 | 0.032 | **0.031** | 0.036 |
| moving_obstructing_box | 0.507 | 0.525 | 0.472 | **0.123** | 0.216 |
| removing_nonobstructing_box | 0.235 | 0.022 | 0.134 | **0.017** | 0.037 |

- With cached masks, bonn_crowd under R3 is 3.5 cm, against 17–24 cm in live runs. The masked tracker is **chaotic**: judge by groups, not single sequences.

**Tier 1** (on R3; group change vs R3, negative = better):

| Group | 8 bins | 4 bins | Student-t (track + map) | Student-t (track) | T1 combined |
|---|---|---|---|---|---|
| static | **−48** | −6 | +2 | +2 | −33 |
| low_dynamic | **−63** | +10 | −22 | −43 | −41 |
| people_tum | **−57** | −26 | −26 | −15 | −43 |
| people_bonn | −3 | +67 | +156 | +165 | +81 |
| objects_bonn | 0 | +22 | +12 | −9 | +25 |
| **all** | **−38** | +9 | +10 | +3 | −12 |

**Winner: A1a, 8-direction distance maps.** An edge only matches edges facing the same way.
- Median ATE fell from 8.9 to 4.0 cm.
- It fixed fr1_desk (0.031 m, better than plain) and sitting_xyz (0.028 m).
- Only sitting_halfsphere stayed broken (0.98 m).
- It cost about a quarter of the speed.

**Tier 2** (on 8 bins; only 8 of 12 sequences finished; change vs 8 bins on those 8):

| Fix | vs 8 bins |
|---|---|
| A2 appearance check | +106 % |
| A4a near-side depth for jump edges | −4 % |
| A4b A4a + drop far-side jump edges | −5 % (sitting_halfsphere 0.226 m) |
| B9 mask bridging, 5 frames | +24 % |

**The chain stopped on 7 Nov during Tier 2** (32 of 48 runs), probably because the laptop was shut down. Tiers 3 (B6 static weights, A3 ICP) and 4 (B7 iterative segmentation) never ran as planned. A3 was later run directly (section 12).

---

## 12. Phase 9: Accuracy push and the best configuration (27–28 Nov)

### 12.1 The sitting_halfsphere failure

- Only about 9 % of edges are masked on most frames. The failure sits in frames ~350–530, where the camera swings hard.
- At that moment about a third of the edges are masked. The masked tracker lost track for **105 frames in a row**, against short bursts for plain DTVO.
- During that stretch plain DTVO made 38 new keyframes and the masked tracker only 12. The masked tracker got stuck on a stale keyframe.
- The true camera speed there is only 0.24 m/s (max 0.50 m/s, 40°/s). The "pose jumped too far" losses were real tracking errors, not an over-strict limit.

### 12.2 "Huber channel + masked channel" fusion

The user asked whether a Huber-loss channel could be fused with the masked channel.
- DTVO already uses Huber, and so does masked DTVO. The "Huber channel" is plain DTVO (R0).
- Fusion makes sense here because the two fail in opposite places: plain is good on static and sitting scenes, masked on walking and Bonn.
- It must **select, not average**. A depth-based judge was built: warp the previous depth with each candidate pose and count the background pixels that line up.

| Config | Idea | sitting_halfsphere | bonn_crowd | Change vs 8 bins (5 seqs) |
|---|---|---|---|---|
| S1 | select every frame | 0.461 | 0.064 | −4 % |
| S2 | select when the masked tracker is weak | 0.496 | 0.060 | +4 % |
| S3 (B6b) | soft masks instead of removal | 0.971 | 0.463 | +77 % |
| S4 | S1 + a plain win forces a keyframe | 0.771 | 0.064 | +20 % |
| S5 | S2 + a plain win forces a keyframe | **0.367** | 0.060 | +2 % |

- **Outcome: not adopted.** Both trackers share the masked keyframes, so neither can escape a stale keyframe.
- The forced-keyframe rule rarely fired, because the chosen frames were still flagged lost.
- All of this is opt-in (`track.select`, `track.select_kf`).

### 12.3 Should the bad sequences be dropped?

Advice given: no.
- Dynamic-SLAM papers all report the sitting_* sequences, so leaving one out looks like cherry-picking.
- The headline barely changes without it.
- A well-explained failure case is good content for the report.

Recommendation: report all 12, plus an "excluding sitting_halfsphere" row and a failure-analysis section.

### 12.4 New research: what helps an edge VO most

The finding: the big gains come from making tracking **stop failing**. Static scenes were already at 1.5–4.6 cm, and the large errors came from runs of lost frames.

| # | Method | Outcome |
|---|---|---|
| **1** | Joint edge + depth (point-to-plane ICP) alignment (REVO / Schenk & Fraundorfer) | **Kept** |
| 2 | Learned edges (TEED, PiDiNet) | not tried (future work) |
| 3 | Organized edge clusters (ROEVO, T-RO 2025) | not tried (future work) |
| 4 | Loop closure (RESLAM) | not tried (changes the project from VO to SLAM) |
| **5** | Edge selection, spread evenly on a grid (EdgeVO-style) | **Kept, in combination with #1** |

### 12.5 The best configuration: E15

| Config | sit_half | walk_xyz | walk_half | crowd | median | vs R3 | vs 8 bins | lost % |
|---|---|---|---|---|---|---|---|---|
| T1_A1a_8bins | 0.982 | 0.186 | 0.217 | 0.033 | 0.040 | −38 % | 0 | 3.8 |
| E1_icp0.3 (#1) | 0.414 | 0.210 | 0.080 | 0.033 | 0.038 | −45 % | −12 % | 1.5 |
| E1_icp1.0 | 0.372 | 0.183 | 0.091 | 0.081 | 0.072 | −34 % | +6 % | 1.5 |
| E5_grid4000 (#5) | 1.258 | 0.342 | 0.202 | 0.040 | 0.038 | −32 % | +9 % | 4.0 |
| E5_grid8000 | 1.590 | 0.186 | 0.181 | 0.068 | 0.063 | −24 % | +22 % | 4.1 |
| **E15_icp0.3_grid4000 (#1 + #5)** | **0.087** | **0.163** | **0.085** | 0.045 | 0.042 | **−53 %** | **−25 %** | **0.9** |

**E15** combines 8-direction maps, depth ICP at weight 0.3, and 4,000 grid-selected edges.
- It beats plain DTVO on **all 12** sequences.
- It is better than 8 bins on 9 of 12 sequences, the same on 1, and worse on 2 (bonn_crowd and the moving box).
- Tracking failures fell by three quarters (3.8 % → 0.9 %).
- **Caution:** sitting_halfsphere's 0.087 m may be partly luck. #5 alone gave 1.26 m and #1 alone 0.41 m. The suggested seed re-run was never done.

**Made permanent (28 Nov):**
- `system.BEST_MASKED_TRACK` / `best_masked_config()` became the default of `run_masked_dtvo.py`.
- `--paper-tracking` reverts to the old tracking.
- Plain DTVO keeps the paper's settings, so the baseline stays fair.
- `run_benchmark --report` writes `results/bench/summary.md`.

**Commit `60ed440` (28 Nov): "Multiple optimisation attempts"** (10 files, +1,771 lines).

**Progress since Review 2:**

| | At Review 2 | After the accuracy work |
|---|---|---|
| bonn_crowd error | 15.8 cm (live) | 4.5 cm (cached masks) |
| Masked vs plain | better on Bonn, worse on sitting and static | better on all 12 |
| Median over 12 sequences | not measured | 4.2 cm (plain 36.8 cm) |
| Lost frames | 17 % on bonn_crowd | 0.9 % on average |
| Speed | ~5.6–5.9 fps | ~3.9 fps (benchmark, 3 jobs) |

---

## 13. Phase 10: Speed, from 4 fps to 30 fps on a CPU (28 Nov)

**Constraints:**
- The tracking method was frozen.
- The target device has **no GPU**, so CUDA could not be used.
- Target: **25–30 fps**.
- Every speed-up had to be checked for exactness against the frozen version.
- One final commit was to hold all the optimisations.

### 13.1 Where the time went (E15, before)

```
 prepare 20 ms ─► edges + DT maps 76 ms ─► masks/motion 31 ms ─► tracking 61 ms ─► mapping 58 ms
                                                                    total ≈ 246 ms (~4 fps)
```

The 8-direction maps (8 maps per level) and the depth normals had tripled the edges + DT cost.

### 13.2 Exact Python speed-ups (×1.9, byte-identical trajectories)

| Change | Effect |
|---|---|
| Per-frame identity cache (`common/memo.py`): Sobel, depth discontinuities, vertex/normal maps were computed 2–4× per frame | biggest single gain |
| Shared thread pool (`common/pool.py`): 27 DT maps per frame and the edges per level in parallel | edges + maps 65 → 44 ms |
| Numba kernels (`dtvo/kernels.py`): projection, orientation bins, bilinear sampling | tracking and mapping ~25 % faster |
| Projection reuse in LM, one Jacobian product per keyframe pair | – |
| ROI-limited morphology in the depth cut-out | edge filter 26 → 14 ms |
| Prefetch pipeline (`dtvo/pipeline.py`): the next frame is prepared in a background thread | +15 % |
| Background mapping (`MappingConfig.background`) | **slower** under Python's GIL, so left off |

Standalone speed: walking_xyz 3.8 → 7.0 fps, bonn_crowd 5.4 → 10.5 fps. All 12 trajectories were byte-identical to the frozen commit.

### 13.3 C++ core (pybind11 + Eigen, `src/cpp/`, ~2,300 lines)

**What was ported:**
- `track`: tracking, chunked and parallel; matches Python to ~1e-15 per call.
- `window_step`: window optimisation and marginalisation, with parallel pairs and Schur complement.
- `dt_pyramid`: an exact integer Felzenszwalb EDT, bit-identical to OpenCV's precise DT, with gradients sampled on the fly.
- `vertex_normal_maps`, `downsample_depth`, `forward_zbuffer`: bit-identical.
- `cut_out`: the depth cut-out, bit-identical on all 1,382 test detections. This needed NumPy's float32 `arange` rules emulated exactly.

**How it is built and used:**
- `scripts/build_cpp.sh` builds it with `-O3 -march=native -ffp-contract=off` into `src/dtvo/_core*.so`.
- `DTVO_CPP=0` forces the Python path.
- The GIL is released in every C++ call.

| Stage (cached detections, standalone) | walking_xyz | bonn_crowd |
|---|---|---|
| Python, frozen | 3.8 | 5.4 |
| Exact Python speed-ups | 7.0 | 10.5 |
| C++ tracking + mapping | 13.9 | 15.3 |
| + C++ DT maps | 16.1 | 17.2 |
| + C++ prep helpers, parallel cut-outs | 18.7 | 24.0 |
| + parallel tracking | 22.3 | 27.2 |
| + parallel mapping | 26.2 | 29.6 |

### 13.4 The detector on a CPU

Porting YOLO to C++ would not help. PyTorch, ONNX Runtime and OpenVINO already run the network in optimised C++; the Python around it is ~3 ms of ~100 ms. What matters is the model size and the input resolution.

| Detector | YOLO time per frame (CPU) | Live end-to-end |
|---|---|---|
| `coco`: YOLO11s-seg 640 (PyTorch) | ~98 ms | 8.2–8.4 fps |
| `coco_fast`: YOLO11n-seg 320 (OpenVINO) | ~14.5 ms | 23.4 fps |
| `coco_fast_int8`: same, INT8 | ~8.7 ms | 22.3–24.0 fps |

**INT8** is post-training quantisation with NNCF.
- The detection head is kept in floating point.
- It was calibrated on 300 frames from 12 non-benchmark sequences.
- No training or distillation was needed.

**Detection agreement:**

| Compared | Objects missed | Mask overlap | Frames with a person missed |
|---|---|---|---|
| INT8 nano vs FP32 nano | 4.7 % | 0.97 | 4.7 % |
| FP32 nano vs YOLO11s-640 | 25.3 % | 0.84 | 14.2 % |
| INT8 nano vs YOLO11s-640 | 25.8 % | 0.84 | 14.7 % |

**VO accuracy with each detector** (C++ core, 12 sequences):

| | YOLO11s-640 | nano-320 | nano-320 INT8 |
|---|---|---|---|
| vs YOLO11s, all 12 | 0 | +6 % | +14 % |
| vs YOLO11s, without sitting_halfsphere | 0 | +12 % | **+1 %** |
| sitting_halfsphere | 0.307 | 0.192 | 1.284 |
| Beats plain DTVO | 11/12 | 11/12 | 11/12 |

INT8 costs almost nothing except on the chaotic sitting_halfsphere.

### 13.5 Getting past 25 fps live

1. **Thread caps** (OpenVINO, OpenCV, pools): 22–24 fps whatever the setting, so no effect.
2. **Masking glue in C++** (cut-out without the GIL, edge split inside each box only): still 21–22 fps.

   Reason: three Python threads (prepare, detect, main) needed 30–45 ms each and shared one GIL, so speeding one up just moved the bottleneck.
3. **Multi-process front end** (`src/dtvo/frontend_mp.py`, flag `--mp`):

   ```
    frame loader ─► [prepare worker A] (even frames) ──┐
                └─► [prepare worker B] (odd frames)  ──┼─► [main process: track + map]
                          │ image, depth, edges        │
                          └──► [YOLO + cut-outs] ──────┘ masks
             all hand-overs through shared memory, so no GIL contention
   ```

   - **Pinning:** each process is pinned to its own cores on the hybrid CPU (main: P-cores 0–7 + E 12–13; YOLO: P-cores 8–11; prepare: E-cores 14–19). YOLO alone on E-cores dropped to 13 fps, so placement matters.
   - **Environment overrides:** `DTVO_CPUS_*`, or `DTVO_CPUS=off` to disable pinning.
4. **C++ DT rewrite:**
   - chunked jobs on a dedicated pool, reused buffers, a row pass that skips empty columns, and a blocked combine;
   - 11 → 5 ms per build, still bit-identical to OpenCV;
   - edge orientations are now computed once per frame in the workers.

**Final speeds** (CPU only, 300 frames):

| | Before step 3 | **Final** |
|---|---|---|
| Live YOLO INT8, bonn_crowd | 21.8 fps | **33.0 fps** |
| Live YOLO INT8, walking_xyz | 21.0 fps | **29.2–29.9 fps** |
| Cached detections, bonn_crowd / walking_xyz | 28.5 / 24.5 fps | **35.8 / 32.6 fps** |

**The 25–30 fps target was met.** Cached `--mp` runs are bit-identical to the reference runs.

### 13.6 Three timing bugs found and fixed

1. **C++ thread-pool race:** a straggler worker could take a chunk of the *next* job. It was rare until the new DT code triggered it (a 1.4 cm mismatch on bonn_crowd). Fixed with per-job state and an active-worker count.
2. **Ultralytics changes OpenCV globally:** importing it sets OpenCV to 0 threads, and `cv2.Canny` marks slightly different edges on its single-thread path (18 frames of a test run differed). So every earlier run that loaded live YOLO in the same process (`run_masked_dtvo.py`, threaded live runs) used slightly different edges from the cached benchmark.
   - Fix: the detector restores the thread count, and `edges.py` forces at least 2 threads; any count ≥ 2 gives identical edges.
3. **Eigen on P-cores vs E-cores:** Eigen picks its matrix-product blocking from the cache sizes of whichever core it first runs on, and P- and E-cores report different caches. So the window optimisation's rounding depended on the scheduler, for example landing on an E-core while YOLO was busy.
   - Fix: `Eigen::setCpuCacheSizes` with fixed values at module load.

After the fixes, threaded and multi-process live runs give the same ATE every time (0.2254 m on the walking_xyz live test). The fixes were confirmed with OpenVINO running in the background and with the whole run pinned to E-cores. FTZ/DAZ floating-point modes were checked and ruled out.

### 13.7 Final C++ accuracy check (re-run, 29 Nov)

| Group (geometric mean vs R3) | Python E15 | C++ E15, before fixes | **C++ E15, after fixes** |
|---|---|---|---|
| static | −53.3 % | −51.2 % | −51.1 % |
| low_dynamic | −89.3 % | −79.6 % | −79.6 % |
| people_tum | −74.9 % | −77.2 % | −77.8 % |
| people_bonn | +7.2 % | +15.6 % | +15.6 % |
| objects_bonn | +9.0 % | +11.1 % | +11.4 % |
| **all** | **−53.2 %** | −47.3 % | **−47.5 %** |

- Ten of the 12 sequences were unchanged by the fixes.
- The Python–C++ gap comes almost entirely from **sitting_halfsphere** (0.087 m Python vs 0.307 m C++).
- The C++ maths matches Python to ~1e-15 per call. It sums in a different order, and this tracker amplifies tiny differences on that sequence.
- **Python is slightly more accurate. C++ is ~5–8× faster with nearly the same accuracy, so C++ is the version to use.**

---

## 14. Final results

### 14.1 Accuracy: all 12 sequences (ATE RMSE in metres)

| Sequence | Group | Plain DTVO (R0) | Review-2-era masked (R3) | Best tier 1 (8 bins) | **Final, Python (E15)** | **Final, C++ (E15_cpp)** | C++ + INT8 nano detector |
|---|---|---|---|---|---|---|---|
| fr1_desk | static | 0.078 | 0.183 | 0.031 | **0.027** | **0.026** | 0.028 |
| structure_notexture_far | static | 0.016 | 0.016 | 0.015 | **0.014** | **0.014** | 0.014 |
| long_office_household | static | 0.048 | 0.049 | 0.046 | **0.039** | 0.046 | 0.042 |
| sitting_xyz | low dynamic | 0.032 | 0.155 | 0.028 | **0.027** | **0.027** | 0.029 |
| sitting_halfsphere | low dynamic | 0.178 | 1.297 | 0.982 | **0.087** | 0.307 | 1.284 |
| walking_xyz | people (TUM) | 1.066 | 0.536 | 0.186 | **0.163** | 0.186 | 0.216 |
| walking_halfsphere | people (TUM) | 0.682 | 0.408 | 0.217 | 0.085 | **0.058** | 0.097 |
| bonn_crowd | people (Bonn) | 1.011 | 0.035 | 0.033 | 0.045 | 0.044 | **0.025** |
| bonn_person_tracking | people (Bonn) | 0.519 | 0.055 | 0.055 | **0.049** | 0.059 | 0.051 |
| bonn_balloon | objects (Bonn) | 0.501 | 0.031 | 0.035 | 0.034 | 0.034 | **0.031** |
| bonn_moving_obstructing_box | objects (Bonn) | 0.507 | 0.123 | **0.104** | 0.143 | 0.146 | 0.173 |
| bonn_removing_nonobstructing_box | objects (Bonn) | 0.235 | **0.017** | 0.018 | 0.018 | 0.018 | 0.020 |
| **Median** | | 0.368 | 0.089 | 0.040 | 0.042 | 0.045 | 0.037 |
| **vs R3 (geometric mean)** | | +115 % | 0 % | −38 % | **−53 %** | **−47.5 %** | −40 % |
| **Better than plain** | | – | 7/12 | 11/12 | **12/12** | 11/12 | 11/12 |
| **Lost frames** | | 5.4 % | 6.5 % | 3.8 % | **0.9 %** | 1.3 % | 1.6 % |

### 14.2 How the headline error improved over time

```
 Plain DTVO                         ████████████████████████████████████  36.8 cm median
 Masked, class prior only (R1)      ██████████████████████                22.2 cm
 + occlusion fix (R2)               █████████████████                     17.4 cm
 + depth motion check (R3)          █████████                              8.9 cm
 + 8-direction DT maps (T1)         ████                                   4.0 cm
 + depth ICP + grid edges (E15)     ████                                   4.2 cm median,
                                                                           −25 % geomean vs T1,
                                                                           lost frames 3.8 → 0.9 %
 C++ port (E15_cpp)                 █████                                  4.5 cm, ~5–8× faster
```

The median alone hides the E15 gain. E15's gain is in the hard sequences (walking_halfsphere 0.22 → 0.085, sitting_halfsphere 0.98 → 0.087) and in far fewer lost frames.

### 14.3 Speed over time

```
 Python, Review-2-era masked DTVO      ~6 fps
 Python, E15 (8 bins + ICP)            3.8 fps   (walking_xyz, cached detections)
 + exact Python speed-ups              7.0 fps
 + C++ tracking/mapping/DT/helpers    26.2 fps
 + multi-process front end, DT rewrite 32.6 fps  (cached) │ 29–30 fps live, YOLO INT8 on CPU
                                                         │ 33 fps live on bonn_crowd
```

---

## 15. Every fix tried: kept or rejected

| Fix | What it does | Result | Kept? |
|---|---|---|---|
| Edge masking by class prior (R1) | remove edges of suspect classes | huge wins on Bonn; hurt static and sitting | yes (base) |
| Keyframe guards + edge budget | refuse weak keyframes; give back low-prior objects | removed metre-scale blow-ups | yes |
| Window shift limit | undo window steps > 10 cm / 10° | part of blow-up fix | yes |
| Speed limit + damped coasting | > 5 cm / 8° per frame = lost | fixed degenerate "100 % matched" poses | yes |
| Occlusion handling (R2) | ignore keyframe points behind the mask | better rotation; did not fix jitter | yes |
| Depth motion check + blobs (R3) | depth change decides what moves | fixed sitting_xyz, Bonn objects | yes |
| A1a 8-direction DT maps | match edges of similar direction | −38 % vs R3; best tier 1 | **yes** |
| A1a 4 directions | same with 4 bins | +9 % | no |
| A1b Student-t weights | residual-fitted robust weights | +3 % / +10 % | no |
| A2 appearance check | down-weight dissimilar matches | +106 % vs 8 bins | no |
| A4a/b depth-jump edge sides | near-side depth; drop far side | −4 % / −5 % (partial run) | no (small gain, partial data) |
| B9 mask bridging | keep missed person's mask 5 frames | +24 % | no |
| B6b soft static weights (S3) | keep people at low weight | +77 %, bad on crowds | no |
| S1/S2 plain-vs-masked selection | depth judge picks a pose per frame | ±4 %; halves sitting_halfsphere but hurts crowd | no |
| S4/S5 selection + forced keyframe | plain win starts a keyframe | +20 % / +2 % | no |
| **A3 depth ICP (#1), weight 0.3** | edge + point-to-plane in one solve | −12 % vs 8 bins, lost 3.8 → 1.5 % | **yes** |
| A3 weight 1.0 | stronger ICP | +6 % | no |
| #5 grid edge selection alone | 4,000 / 8,000 evenly spread edges | +9 % / +22 % | only with #1 |
| **E15 = 8 bins + ICP 0.3 + grid 4000** | combination | −53 % vs R3, 12/12 vs plain | **yes (default)** |
| Background mapping thread | mapping overlaps tracking | slower under the GIL | no (off) |
| Thread caps | limit YOLO/OpenCV threads | no effect | no |
| Multi-process front end + C++ DT rewrite | remove GIL contention | 21 → 29–33 fps live | **yes** |
| YOLO nano-320 INT8 (OpenVINO) | small fast CPU detector | +1 % ATE without sitting_halfsphere | yes, for live CPU use |
| Never run (tiers 3–4, new models) | B6a hard + soft weights, B7 iterative segmentation, B8 flow, B10 SAM2, A5 learned edges | – | – |

---

## 16. Bugs found and lessons learned

**About this tracker:**
- **It is chaotic.** Tiny changes such as rounding, one different mask or a different keyframe decision can move one sequence's ATE by ±20 % or more. sitting_halfsphere gave 0.087, 0.19, 0.31, 0.37, 0.98 and 1.28 m across near-identical variants. Judge changes by groups of sequences, never by one.
- **Repeatability comes first.** Without the detection cache, single runs varied by ±40 %, and several early "wins" (the occlusion fix on walking sequences) turned out to be inconclusive.
- **Masking adds its own error.** Fewer edges means weaker keyframes, more jitter and more lost frames. The keyframe guards, depth ICP and 8-direction maps all work by making the tracker cope with fewer edges.
- **Large errors come from lost-frame runs, not from imprecise good frames.** Methods that keep tracking alive (depth ICP) helped most.
- **Plain DTVO is still better when people barely move** and the camera swings fast (sitting_halfsphere). That is the main remaining failure case.

**Engineering bugs found along the way:**

| Bug | Symptom | Fix |
|---|---|---|
| Rotation drift | tracking blew up | re-orthonormalise rotations |
| Bonn ground truth frame | wrong errors | Bonn GT is the marker frame |
| Bonn static zip | 908 missing depth images | drop incomplete pairs |
| Weak keyframes slid by window | metre-scale jumps at keyframes | keyframe guards, shift limit |
| Degenerate pose with 100 % "matched" | poses hundreds of metres off | speed limit for any match ratio |
| GPU detection nondeterminism | ±40 % run-to-run | detection cache |
| Float32 priors (0.7 → 0.69999) | edge budget broke | store float64 |
| OpenCV erode border = FLT_MAX | 1-px ring of 3.4e38 depths in the motion check | kept identical in C++ (documented quirk) |
| NumPy float32 `arange` rules | 14 / 1,382 C++ cut-out mismatches | emulated exactly → 0 / 1,382 |
| C++ pool race | rare 1.4 cm mismatch | per-job state |
| Ultralytics sets OpenCV threads to 0 | Canny edges differed in some frames | restore threads; force ≥ 2 for Canny |
| Eigen cache sizes per core type | results depended on the scheduler | fixed Eigen cache sizes |
| `spawn` re-ran the main script | worker processes restarted the benchmark | suppress main-module re-import |
| Plain DTVO in `run_masked_dtvo` nondeterministic | 0.48–0.71 m on a 90-frame clip | explained by bug 2 above (live YOLO in-process) |
| Very short clips (30 frames) | `KeyError: 'rpe_trans_m_per_s'` (no 1 s RPE) | use ≥ 90 frames (not changed) |

---

## 17. Promised deliverables vs what was delivered

| Deliverable (proposal / Review 1) | Status |
|---|---|
| Canny + distance-transform tracking | ✅ done |
| 5-class weighted edge alignment, coarse-to-fine | ✅ done |
| Sliding-window local mapping (LM + Schur + marginalisation) | ✅ done |
| RGB-D mode | ✅ done |
| Monocular random-depth mode | ❌ not done (RGB-D only, deliberate) |
| ATE / RPE evaluation on TUM | ✅ done (TUM + Bonn, 39 sequences available, 12-sequence benchmark) |
| Comparison vs ORB-SLAM2 / DSO | ❌ not done; all comparisons are against plain DTVO (same backbone) |
| Ablation study | ✅ largely: R0–R4 references, tier 1 and 2, E-series, selection variants (`results/bench/`) |
| Real-time / fps study | ✅ done: 29–33 fps live on a CPU without a GPU |
| Moving-obstacle detection model | ✅ done with pretrained YOLO (no training needed); 3 modes compared |
| Filter moving edges before DT | ✅ done, with depth cut-out, occlusion handling, motion check |
| Per-object motion check (O4, core contribution) | ✅ done (depth-change log-odds + depth blobs) |
| Semi-synthetic X sweep (O5) | ❌ not done |
| "Breaking point X" curve (O2) | ❌ not measured as a curve; edge share on movers measured per sequence (15 % avg, 46 % max on walking_xyz) |
| Live camera tracking | ⚠️ the pipeline runs live-capable at 30 fps on dataset playback; no physical camera input |
| TartanAir | ❌ dropped at scope revision |

---

## 18. Known limitations and future work

**Limitations:**
- **sitting_halfsphere**: still the weak case. 0.087 m (Python) is probably partly luck, and C++ gives 0.307 m against plain's 0.178 m. The masked tracker can still lose track when a third of the edges are masked during a fast swing. The seed re-run to confirm the Python number was never done.
- **No loop closure or global map.** Drift is never corrected, and walking_xyz stays at ~16–19 cm while dynamic SLAM papers report 1–2 cm there.
- **Masks label what *could* move.** The motion check corrects this, but it depends on the estimated pose (two passes per frame).
- **COCO has no class for balloons or boxes.** Depth blobs cover part of that gap.
- **The live small detector** misses ~14.7 % of frames with a person, against the large model. ATE is only +1 % worse outside sitting_halfsphere, but walking scenes are more sensitive.
- **Live fps assumes this CPU's core layout** (i7-13650HX, 6 P + 8 E cores). The automatic pinning falls back sensibly elsewhere but was only measured here.

**Future work (ranked by expected value):**
1. Seed re-runs to measure how much of each sequence's ATE is luck.
2. Learned edges (TEED / PiDiNet) for more repeatable edges.
3. Loop closure and relocalisation (RESLAM-style). The biggest drop in absolute error, but it changes the project from VO to SLAM.
4. Organized edge clusters (ROEVO), so a whole object outline can be rejected at once.
5. Finish tiers 3–4 (hard + soft static weights, iterative segmentation) and the leave-one-out ablation.
6. Compare against ORB-SLAM2 / DSO, and run the semi-synthetic X sweep from the original objectives.

---

## 19. Code map, how to run, and how results were checked

```
src/
  common/      dataset loader, Tk picker, preprocessing, adaptive Canny edges, run folders,
               memo.py (per-frame cache), pool.py (shared thread pool)
  dtvo/        tracking.py, local_mapping.py, system.py (DTVO, BEST_MASKED_TRACK),
               evaluation.py, se3.py, visualise.py, kernels.py (numba),
               pipeline.py (prefetch), frontend_mp.py (multi-process front end), _core*.so (C++ build)
  detection/   detector.py (coco / coco_fast / coco_fast_int8 / yoloe_*), priors.py,
               object_mask.py (box 3), associate.py (box 4), motion_check.py (step 8),
               masking.py (MovingObjectMask), cache.py (CachedDetector), visualise.py
  cpp/         pybind11 + Eigen core: track.cpp, mapping.cpp, dtmaps.cpp, prep.cpp, masks.cpp,
               pool.hpp, module.cpp, CMakeLists.txt
  tests/       19 pytest tests
  run_dtvo.py, run_detection.py, run_masked_dtvo.py, run_benchmark.py,
  build_detection_cache.py, demo_edges.py, demo_moving_edges.py
scripts/
  download_datasets.sh, build_cpp.sh, quantize_yolo.py,
  speed_bench.py, live_bench.py, main_thread_timing.py, yolo_cpu_bench.py, detector_speed.py,
  cpp_parity.py, cpp_dt_check.py, cpp_prep_check.py, cpp_zbuf_check.py, cpp_cut_check.py,
  dt_microbench.py, compare_det_caches.py, process_video.py
```

Size: about 8,600 lines of Python and 2,300 lines of C++.

**Typical commands** (conda env `312ml`):

```bash
bash scripts/build_cpp.sh                                    # build the C++ core
python -m src.run_masked_dtvo datasets/bonn/rgbd_bonn_crowd  # masked vs plain, best config
python -m src.run_masked_dtvo ... --mode coco_fast_int8 --mp # live CPU setup, ~30 fps
python -m src.run_benchmark E15_cpp --jobs 3                 # 12-sequence benchmark
python -m src.run_benchmark --report                         # tables → results/bench/summary.md
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest src/tests -p no:cacheprovider
```

- Useful switches:
  - `--paper-tracking` (old tracking);
  - `--no-guard`, `--no-occlusion`, `--no-motion`, `--no-blobs` (ablations);
  - `DTVO_CPP=0` (Python path);
  - `DTVO_CPUS=off` (no pinning).

**How exactness was checked:**
- Every Python speed-up produced byte-identical trajectories on all 12 sequences against the frozen commit.
- The C++ checks:
  - `cpp_parity.py`: tracking/mapping match to ~1e-15 (102/102);
  - `cpp_dt_check.py`: 0/96 DT maps differ;
  - `cpp_cut_check.py`: 0/1,382 cut-outs differ;
  - `cpp_prep_check.py`, `cpp_zbuf_check.py`: 0 differences.
- Cached `--mp` runs are bit-identical to the 300-frame reference trajectories in `results/speed/`.
- All 19 unit tests pass.

---

## 20. Where everything is stored

| What | Where |
|---|---|
| Presentation decks (proposal, Review 1, Review 2) | `VR eng ppt-3.pdf` (Review 2 = pages 15–23) |
| Objectives and pipeline design | `papers/project_objectives.md`, `papers/pipeline_flowchart.md` |
| Reference papers | `papers/` (DTVO, EdgeVO, EEDVO, ...) |
| Detection study (38 sequences, 3 modes) | `results/detection/` |
| Masked vs plain runs, Oct–Nov | `results/2026-10-19_*` … `results/2026-11-06_*_run_masked_dtvo/` |
| Plain DTVO demo videos (static vs walking) | `results/2026-11-02_17-37-08_run_dtvo/` |
| Distance-transform figures | `results/figures/` |
| Moving-edges demo video | `output_videos/moving_edges_freiburg3_walking_xyz.mp4` |
| 12-sequence benchmark (every config) | `results/bench/summary.md`, `leaderboard.csv`, `groups.csv`, `tiers.json`, `runs/` |
| Detection caches | `results/bench/det_cache/` |
| Speed benchmarks and reference trajectories | `results/speed/` |
| Models (YOLO .pt, ONNX, OpenVINO FP32/INT8) | `models/` |
| Datasets (TUM, Bonn: 39 sequences, ~47,000 frames) | `datasets/` |

**Git history:**

| Commit | Date | Content |
|---|---|---|
| `62efc92` | 20 Oct | DTVO reimplementation + detection + masked DTVO with keyframe guards |
| `ae95389` | 6 Nov | speed limit, moving-edges demo, Review 2 deck |
| `60ed440` | 28 Nov | occlusion fix, motion check, detection cache, benchmark runner, all tier fixes, E15 as default |
| *(uncommitted)* | 28–29 Nov | all speed work: exact Python speed-ups, numba kernels, prefetch pipeline, C++ core, OpenVINO/INT8 detectors, multi-process front end, determinism fixes, speed/check scripts. This was planned as one final commit. |
