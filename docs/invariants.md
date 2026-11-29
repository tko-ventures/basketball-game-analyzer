# Performance, Pruning, Bug Properties, and Invariants (`feat/speed-prune-properties-invariants`)

This document summarises the four-pillar engineering overhaul on branch `feat/speed-prune-properties-invariants` (branched from `main` at `04e3475`):

1. **Pruning & Deduplication (`6c4dd71`)**: removed dead modules, completed M0–M9 one-off scripts, duplicated CLI/labeller UI code, and fixed `bga backends`.
2. **Core, Security, & Ingest Hardening (`2ca7130`)**: strengthened security oversight, agent identity, gold leakage guards, config/codehash/stage/pipeline contracts, ingest, and eval edge cases.
3. **Pure-Python Speed Optimizations (`c0834dd`)**: vectorized geometry/clustering hot paths, tightened Viterbi possession DP (`O(T * P^2)` to `O(T * P)`), and sped up `code_keys` / `config_hash` / `transitions_to_shots`.
4. **Live Layer Invariants (`ba0037c`, dev-gold verified in `fd06c27`) + Formal Proofs & Property Suites (`tests/test_properties_bugs.py`, `tests/test_properties_invariants.py`)**: eliminated homography sign/scale, `court/smooth` NaN-slice, linking, identity, numbers, and ball/shot invariants, backed by SymPy algebraic proofs and Hypothesis property tests covering all 68 historical bugs (`B01`–`B68`).

---

## 1. Pillar 1 — Pure-Python Speed Optimizations (`c0834dd`)

Measured on Apple M1 Max (`7` modified files: `src/bga/positions/base.py`, `src/bga/identity/base.py`, `src/bga/identity/game.py`, `src/bga/link/greedy.py`, `src/bga/numbers/base.py`, `src/bga/export/radar.py`, `src/bga/ball/fused.py`):

| Benchmark / Layer | Before | After (`c0834dd`) | Notes |
|---|---:|---:|---|
| `code_keys` (106 configs) | `10.346s` cold / `13.634s` warm | `1,732.15 ms` cold / `782.44 ms` warm | `17.4x` warm speedup |
| `config_hash` x1000 | `1,178.27 ms` | `46.31 ms` | `25.4x` speedup |
| `transitions_to_shots` (432k, 180 shots) | `28.47 ms` | `0.46 ms` | `61.9x` speedup |
| `cluster_team_tracks` | `2.06 ms` (`N=250`) | `3.06 ms` (`N=250`), `10.61 ms` (`N=600`) | Vectorized clustering & Ruff refactor |
| `positions/bbox_bottom` (929 dev frames, warm) | `4,516.1 ms` | `140.10 ms` | `32.2x` warm speedup |
| `positions/bbox_bottom` (fresh subprocess) | `7.202s` | `1.606s` | `4.5x` speedup |
| `link/greedy` (warm dev) | `236.1 ms` | `58.87 ms` | `4.0x` speedup |
| `ball/fused` (warm dev) | `282.8 ms` | `94.07 ms` | `3.0x` speedup |
| `identity/game` (warm dev) | — | `80.08 ms` | Vectorized scoring / pooling |
| `smooth_homographies` (all 9 dev shots) | — | `404.64 ms` | Windowed smoothing over dev shots |

Dev eval CLI wall times measured during this phase (`2ca7130` dev tree): `bga eval-positions` `1.672s`, `bga eval-ball` `2.257s`, `bga eval` `2.602s`.

---

## 2. Pillar 2 — Dead Code & Script Pruning (`6c4dd71`)

Tracked Python footprint on `main` (`04e3475`) vs post-prune (`6c4dd71`) and post-Step 4 (`fd06c27`):

- **`04e3475` (`main`)**: `216` `.py` files, `43,204` lines
- **`6c4dd71` (Step 1 prune)**: `194` `.py` files, `38,960` lines (`-22` `.py` files, `-4,244` lines)
- **`fd06c27` (Step 4 committed)**: `194` `.py` files, `40,055` lines

### Deleted Scripts and Modules (`6c4dd71`)

- **21 completed M0–M9 scripts removed**: `scripts/box_gold.py`, `scripts/box_gold_v1.py`, `scripts/check_labeller.py`, `scripts/compare_shots.py`, `scripts/court_geometry.py`, `scripts/court_keyframes.py`, `scripts/court_prefill.py`, `scripts/court_propagate.py`, `scripts/court_train_manifest.py`, `scripts/extract_shot_frames.py`, `scripts/number_gold.py`, `scripts/prefill_tracks.py`, `scripts/probe_reid.py`, `scripts/probe_train_speed.py`, `scripts/qa_court_overlay.py`, `scripts/r4_sheets.py`, `scripts/review_sheets.py`, `scripts/sam_to_tracks.py`, `scripts/shot_diff_sheet.py`, `scripts/team_gold_sheets.py`, `scripts/track_sheets.py`.
- **Dead / unused modules & tests removed**: `src/bga/detect/onnx_rfdetr.py`, `src/bga/remote/sam2_boxmask.py`, `tests/test_nms.py`, and unused helpers trimmed across `src/bga/court/propagate.py`, `src/bga/eval/churn.py`, and `src/bga/review/sheets.py`.
- **Consolidations & fixes**: shared evaluation helpers consolidated in `src/bga/cli.py` (alongside fixing `bga backends`), and shared UI styles/helpers extracted into `tools/labeler/static/common.css` and `tools/labeler/static/common.js` across `boxes.html`, `court.html`, `events.html`, `holders.html`, `numbers.html`, and `shotgold.html`.

---

## 3. Pillar 3 — Historical Bug Properties `B01`–`B68` (`tests/test_properties_bugs.py`)

`tests/test_properties_bugs.py` implements **68 test methods** (`test_b01_*` through `test_b68_*`): **61** Hypothesis `@given` property tests and **7** deterministic structural/packaging checks (`b15`, `b40`, `b48`, `b49`, `b56`, `b57`, `b61`).

### Court Geometry & Positions (`B01`–`B07`, `TestCourtGeometryBugProperties`)

| ID | Property Test (`tests/test_properties_bugs.py`) | Kind | Target Module / Surface |
|---|---|---|---|
| `B01` | `test_b01_homography_sign_and_scale_invariance` | `@given` | `bga.positions.base.project` |
| `B02` | `test_b02_low_camera_partial_visibility_and_mask_safety` | `@given` | `bga.court.propagate` (`court_mask`, `court_to_image`, `landmarks`) |
| `B03` | `test_b03_court_labeller_clamping_and_transactional_sign` | `@given` | `tools.labeler.server` |
| `B04` | `test_b04_degenerate_dlt_and_collinear_preservation` | `@given` | `bga.court.smooth.smooth_homographies` |
| `B05` | `test_b05_project_singularity_and_scale_totality` | `@given` | `bga.positions.base.project` |
| `B06` | `test_b06_clean_track_paths_total_on_short_and_jumpy_paths` | `@given` | `bga.positions.base.clean_track_paths` |
| `B07` | `test_b07_eval_court_json_closure_and_pretrained_weights_cell` | `@given` | `bga.eval.court.summarise`, `bga.cli._weights_cell` |

### Detection, Training, Modal, & Colab (`B08`–`B18`, `TestDetectAndTrainBugProperties`)

| ID | Property Test (`tests/test_properties_bugs.py`) | Kind | Target Module / Surface |
|---|---|---|---|
| `B08` | `test_b08_rfdetr_category_map_drops_placeholder_and_uses_model_names` | `@given` | `bga.train.detect_data.category_map` |
| `B09` | `test_b09_detect_data_write_image_preserves_bounds` | `@given` | `bga.train.detect_data._write_image` |
| `B10` | `test_b10_gold_leakage_blocks_all_schemas_and_same_game_upload` | `@given` | `bga.train.leakage` (`assert_no_gold`, `manifest_clips`) |
| `B11` | `test_b11_collect_records_launch_commit_not_current_head` | `@given` | `bga.train.run.collect` |
| `B12` | `test_b12_remote_exists_propagates_non_notfound_errors` | `@given` | `bga.train.run._remote_exists` |
| `B13` | `test_b13_invalidate_runs_transitive_closure_and_weight_files` | `@given` | `bga.train.run` (`invalidate_runs`, `weight_files`) |
| `B14` | `test_b14_wait_survives_auth_and_timeout_errors` | `@given` | `bga.train.run.wait` |
| `B15` | `test_b15_modal_container_env_and_pins` | deterministic | `bga.remote.{modal_runner,modal_train}` (`VOLUME_ENV`, `bookworm`) |
| `B16` | `test_b16_colab_utf8_stream_tempdir_and_retry` | `@given` | `bga.remote.colab_train` (`_wait_for_remote_training`, `_staging_tempdir`, `_retry_transfer`) |
| `B17` | `test_b17_modal_spend_matches_exact_billing_sum` | `@given` | `scripts.modal_spend` |
| `B18` | `test_b18_require_provenance_enforces_train_json` | `@given` | `bga.cli._require_provenance` |

### Pipeline, Codehash, Atomicity, & Video I/O (`B19`–`B26`, `TestPipelineAndIOBugProperties`)

| ID | Property Test (`tests/test_properties_bugs.py`) | Kind | Target Module / Surface |
|---|---|---|---|
| `B19` | `test_b19_source_hash_comment_invariant_and_ast_sensitive` | `@given` | `bga.codehash.source_hash` |
| `B20` | `test_b20_check_upstreams_blocks_stale_upstream_laundering` | `@given` | `bga.pipeline.check_upstreams` |
| `B21` | `test_b21_legacy_outputs_stay_usable_after_keyed_write` | `@given` | `bga.pipeline` (`_write_meta`, `stale_sequences`) |
| `B22` | `test_b22_atomic_write_and_subset_meta_union` | `@given` | `bga.paths.write_atomic`, `bga.pipeline._write_meta` |
| `B23` | `test_b23_upstream_loader_never_reads_shots_file` | `@given` | `bga.pipeline._load_upstreams` |
| `B24` | `test_b24_remote_run_layer_streams_partial_results_before_raising` | `@given` | `bga.remote.modal_runner.run_layer` |
| `B25` | `test_b25_frame_reader_exact_parity_and_eof_recovery` | `@given` | `bga.stage.FrameReader` |
| `B26` | `test_b26_selection_params_excluded_from_hashes` | `@given` | `bga.config`, `bga.pipeline` (`SELECTION_PARAMS`, `code_keys`) |

### Team, Tracking, Linking, & Identity (`B27`–`B33`, `TestTrackingIdentityBugProperties`)

| ID | Property Test (`tests/test_properties_bugs.py`) | Kind | Target Module / Surface |
|---|---|---|---|
| `B27` | `test_b27_light_side_requires_unique_light_kit` | `@given` | `bga.team.siglip_kmeans.light_side` |
| `B28` | `test_b28_greedy_link_preserves_intra_frame_row_order` | `@given` | `bga.link.greedy.GreedyLink` |
| `B29` | `test_b29_mask_rows_picks_highest_score_over_closer_duplicate` | `@given` | `bga.track.sam2_video.mask_rows` |
| `B30` | `test_b30_clash_log_bounded_and_unique_pairs` | `@given` | `bga.identity.base.cluster_team_tracks` |
| `B31` | `test_b31_vectorised_clustering_matches_oracle_and_constraints` | `@given` | `bga.identity.base.cluster_team_tracks` |
| `B32` | `test_b32_roster_numbers_excludes_null_entries` | `@given` | `bga.numbers.base.roster_numbers` |
| `B33` | `test_b33_roster_choice_and_logprob_abstain_on_unreadable_tie` | `@given` | `bga.numbers.base.roster_choice`, `bga.identity.base.roster_logprob_scores` |

### Ball, Possession, Shots, & `eval-ball` (`B34`–`B45`, `TestBallAndEvalBallBugProperties`)

| ID | Property Test (`tests/test_properties_bugs.py`) | Kind | Target Module / Surface |
|---|---|---|---|
| `B34` | `test_b34_multi_segment_ball_dp_recovers_all_segments` | `@given` | `bga.ball.fused._track_ball` |
| `B35` | `test_b35_stride_invariant_made_shot_window` | `@given` | `bga.ball.fused._detect_shots` |
| `B36` | `test_b36_static_filter_preserves_held_ball_drops_detached_fixture` | `@given` | `bga.ball.fused._filter_ball_candidates` |
| `B37` | `test_b37_referee_never_gets_possession` | `@given` | `bga.ball.base` (`is_referee_track`, `match_box_to_track`) |
| `B38` | `test_b38_bounded_ball_interp_and_pack_output_in_flight` | `@given` | `bga.ball.base` (`interpolate_ball_2d`, `pack_output`) |
| `B39` | `test_b39_skalski_missed_shot_has_null_rim_frame_and_eval_matches_start` | `@given` | `bga.ball.skalski._run_shot_tracker`, `bga.eval.ball._match_shots` |
| `B40` | `test_b40_skalski_import_does_not_load_sports` | deterministic | `bga.ball.skalski` |
| `B41` | `test_b41_eval_ball_ignores_unverified_and_requires_argmax_shooter` | `@given` | `bga.eval.ball` (`score_events`, `_shooter_matches`) |
| `B42` | `test_b42_shot_rim_pick_keeps_outcome_and_shooter_invariant` | `@given` | `bga.ball.fused._detect_shots` |
| `B43` | `test_b43_free_throw_boundary_clamping` | `@given` | `bga.ball.fused._is_free_throw` |
| `B44` | `test_b44_eval_ball_shooter_bridges_airborne_gt_dropout` | `@given` | `bga.eval.ball._shooter_matches` |
| `B45` | `test_b45_eval_ball_tolerance_scales_with_fps` | `@given` | `bga.eval.ball.score_events` |

### Ingest & Export (`B46`–`B50`, `TestIngestAndExportBugProperties`)

| ID | Property Test (`tests/test_properties_bugs.py`) | Kind | Target Module / Surface |
|---|---|---|---|
| `B46` | `test_b46_ffmpeg_frames_separates_missing_video_and_missing_ffmpeg` | `@given` | `bga.ingest.cuts.ffmpeg_frames` |
| `B47` | `test_b47_apply_split_conforms_to_shots_backend_schema` | `@given` | `bga.cli._apply_split` |
| `B48` | `test_b48_video_shots_default_cuts_omission_safe` | deterministic | `bga.ingest.video.VideoShots` |
| `B49` | `test_b49_eval_ingest_passes_all_shots_evaluates_only_tagged` | deterministic | `bga.eval.ingest.score_cameras` |
| `B50` | `test_b50_open_writer_releases_failures_and_falls_back` | `@given` | `bga.export.radar._open_writer` |

### Labeller, Review Ops, Holders, & Build Hygiene (`B51`–`B61`, `TestLabelerAndToolingBugProperties`)

| ID | Property Test (`tests/test_properties_bugs.py`) | Kind | Target Module / Surface |
|---|---|---|---|
| `B51` | `test_b51_teams_from_title_unicode_whitespace_and_interior_I` | `@given` | `tools.labeler.server.teams_from_title` |
| `B52` | `test_b52_safe_path_allows_in_repo_and_blocks_traversal` | `@given` | `tools.labeler.server.safe_path` |
| `B53` | `test_b53_queue_and_cache_paths_reject_traversal` | `@given` | `tools.labeler.{server,shotgold_api}` |
| `B54` | `test_b54_box_and_number_queues_enforce_cas_and_schema` | `@given` | `tools.labeler.server` (`save_box_frame`, `save_number_review`) |
| `B55` | `test_b55_box_frame_holder_referential_integrity` | `@given` | `tools.labeler.server.save_box_frame` |
| `B56` | `test_b56_boxes_ui_requires_alt_to_drag_selected_box` | deterministic | `tools/labeler/static/boxes.html` |
| `B57` | `test_b57_numbers_ui_is_blind_to_gold_track_number` | deterministic | `tools/labeler/static/numbers.html` |
| `B58` | `test_b58_holders_set_answer_preserves_first_note` | `@given` | `bga.eval.holders.set_answer` |
| `B59` | `test_b59_review_ops_keeps_single_hash_in_notes` | `@given` | `scripts.review_ops.apply_ops` |
| `B60` | `test_b60_save_labels_guards_empty_exports_and_coach_tabs` | `@given` | `tools.labeler.server.save_labels`, `scripts/coach_page.html` |
| `B61` | `test_b61_build_lint_and_deploy_guards` | deterministic | `pyproject.toml`, `scripts/deploy_demo.sh`, `opencv-python-headless` |

### Security Scanners, PR Oversight, & Agent Identity (`B62`–`B68`, `TestSecurityAndIdentityBugProperties`)

| ID | Property Test (`tests/test_properties_bugs.py`) | Kind | Target Module / Surface |
|---|---|---|---|
| `B62` | `test_b62_noqa_reason_torch_load_alias_and_pin_strictness` | `@given` | `scripts.check_pr_oversight._classify_noqa`, `tests.test_security_policy` |
| `B63` | `test_b63_approval_head_binding_and_fail_closed_pagination` | `@given` | `scripts.check_pr_oversight` (`has_approver_approval`, `fetch_pr_reviews`) |
| `B64` | `test_b64_security_digest_pagination_and_rule_allowlists` | `@given` | `scripts.security_digest` (`_fetch_alert_feed`, `collect_gitleaks_allowlists`) |
| `B65` | `test_b65_run_gitleaks_fails_closed_on_checksum_mismatch` | `@given` | `scripts.run_gitleaks._install_binary` |
| `B66` | `test_b66_setup_github_app_escapes_html_and_checks_csrf_slug` | `@given` | `scripts.setup_github_app` (`render_setup_page`, `handle_manifest_callback`) |
| `B67` | `test_b67_agent_git_blocks_all_main_push_forms` | `@given` | `scripts.agent_git.is_main_push` |
| `B68` | `test_b68_agent_gh_preserves_caller_file_and_idempotent_footer` | `@given` | `scripts.agent_gh` (`append_agent_footer`, `_rewrite_body_flag`) |

---

## 4. Pillar 4 — SymPy Proofs, Counterexample Fixes, and Dev-Gold Verification

### SymPy Algebraic Proofs (`tests/test_properties_invariants.py`, `TestSympyAlgebraicProofs`)

`tests/test_properties_invariants.py` contains **16 test methods** across two test classes (**33** collected pytest cases total, including **18** parametrized cases for `test_viterbi_top2_transition_equivalence` over all `3!` permutations and `3` targets):

| Test Method (`TestSympyAlgebraicProofs`) | Exact Statement Proved |
|---|---|
| `test_projective_scale_and_sign_invariance` | Floor-origin scaling factor `w_f = (c * H * [fx, fy, 1]^T)_3` cancels any non-zero projective scale/sign `c`, making `(c*H)/w_f(c) == H/w_f(1)` and projected `(x', y')` invariant. |
| `test_homography_inversion_and_round_trip` | Symbolic 3x3 projective homography inversion satisfies `H^-1 * H = I` and projective round-trip `(H^-1 * (H * [x, y, 1]^T))_{0:2} / z == (x, y)`. |
| `test_fiba_three_point_reflection_symmetry` | Under full-court reflection `(x, y) -> (28 - x, 15 - y)`, distance squared to left basket `(1.575, 7.5)` equals distance squared to right basket `(26.425, 7.5)`, corner three-point `2.99 m` line mirrors symmetrically, and `\|(15 - y) - 7.5\| == \|y - 7.5\|`. |
| `test_viterbi_top2_transition_equivalence` | Across all `6` state orderings (`itertools.permutations([0, 1, 2])`) and all `3` target states, explicit O(P^2) max over predecessor scores identically equals the O(P) top-2 decomposition `max(v[target] + stay, best_other - switch)`. |
| `test_logprob_margin_uniqueness` | For strictly ordered log-probabilities `s1 > s2 > s3`, margins `m_i = s_i - max_{j != i} s_j` are strictly positive for the argmax (`s1`) and strictly negative for all runner-ups (`s2`, `s3`). |
| `test_shot_partition_telescoping_sum` | Contiguous shot segments `[0, c1 - 1]`, `[c1, c1 + c2 - 1]`, `[c1 + c2, n - 1]` have frame counts telescoping identically to `n`. |
| `test_pack_output_frame_conservation` | Disjoint frame partition (`a + b` held, `c` unheld with ball detection, `d` unheld without ball detection) satisfies `held + in_flight + d == total` and `(held + in_flight) - det - b == 0`. |

### Live Code Hardening (`2ca7130` & `ba0037c`) and Counterexample Suite (`TestStep2Through4CounterexampleProperties`)

- **Core, Security, Ingest, & Eval (`2ca7130`)**: hardened `scripts/{check_pr_oversight,agent_identity,security_digest}.py`, `.github/CODEOWNERS`, `src/bga/{config,codehash,stage,paths,pipeline}.py`, `src/bga/ingest/{camera,cuts,hist_diff,video}.py`, `src/bga/positions/{bbox_bottom,ankles_pose}.py`, `src/bga/train/{leakage,appearance_data,number_data}.py`, and `src/bga/eval/{ball,mot,shot_gold}.py`.
- **ML-Layer Invariants (`ba0037c`)**:
  - `src/bga/positions/base.py`: floor-sign/scale normalization in `project`, `_coerce_points`, `_normalize_homography`, and `Inf` mask filtering.
  - `src/bga/court/propagate.py`: `norm3` normalization in `court_to_image`, negative-box & non-finite guards in `court_mask`, and `landmarks` finiteness.
  - `src/bga/court/smooth.py`: `_map` normalization, `keep` filtering prior to `np.nanmedian` (eliminating all 9 `All-NaN slice` warnings in `pytest`), and singular DLT fallback.
  - `src/bga/link/greedy.py`: `raw_tid` split bypass guard, zero/NaN `split_points`, `court_scale`, empty-team `one_owner`, and post-cap `box_counts`.
  - `src/bga/identity/{base,shot,game}.py`, `src/bga/numbers/base.py`, `src/bga/ball/fused.py`: unreadable/referee filtering, empty-shot guard in `GameIdentity`, `confirm_consecutive` `n >= 1` guard, NaN/tie-break normalization in `roster_choice`, `_frame_crops` deduplication, shot/free-throw & `_scene_motion_m` guards.
- **Counterexample Regression Class (`TestStep2Through4CounterexampleProperties`)**: `test_security_oversight_spoof_and_disable_counterexamples`, `test_agent_identity_guards`, `test_gold_leakage_symlink_case_and_keyframes_video`, `test_config_stage_codehash_and_pipeline_guards`, `test_geometry_scale_overflow_and_smooth_warnings`, `test_link_split_same_raw_tid_and_zero_emb_guards`, `test_identity_cap_drop_unreadable_ref_and_game_classes`, `test_numbers_dedup_confirm_and_tiebreak_invariants`, and `test_ball_viterbi_oracle_and_shot_invariants`.

### Dev-Gold Verification (`docs/metrics.md`, `fd06c27` — Dev Only)

No `--held-out` evaluations were run at any point during this branch. Dev-gold evaluations comparing baseline rows in `docs/metrics.md` against `ba0037c` (logged in `fd06c27`):

| Evaluator | Config / Split | Before (`docs/metrics.md`) | After (`ba0037c` / `fd06c27`) | Change |
|---|---|---|---|---|
| `bga eval-positions` | `positions-plk-bbox`@`ceaf95b3`, `dev (9)` | kf med `0.358 (87)`, p90 `0.968`, on-court `0.994`, cov `0.994`, speed p95 `5.00`, `>10 m/s` `0.008`, `0.0 ms/f` (`17398a4`) | kf med `0.358 (111)`, p90 `1.062`, on-court `0.994`, cov `1.000`, speed p95 `5.03`, `>10 m/s` `0.010`, `0.0 ms/f` | Keyframe point coverage `87 -> 111` (`cov` `0.994 -> 1.000`) |
| `bga eval-ball` | `ball-plk-fused-v8-r4`@`7947b5ba`, `dev (107, 718)` | ball F1 `0.884`, poss `0.766`, holder F1 `0.790`, team `0.894`, shot F1 `0.910`, outcome `0.667`, shooter `0.753`, FT F1 `0.909`, attempt F1 `0.893`, `0.09 ms/f` (`5312297`) | Identical across every column (`0.884`, `0.766`, `0.790`, `0.894`, `0.910`, `0.667`, `0.753`, `0.909`, `0.893`, `0.09 ms/f`) | Preserved dev-gold accuracy |
| `bga eval` | `ball-plk-fused-v8-r4`@`7947b5ba`, `v0`, `dev (9 shots)` | `ball-plk-fused-v6-r4`@`452f5cce`: HOTA `0.739`, DetA `0.713`, AssA `0.766`, IDF1 `0.864`, MOTA `0.766`, IDSW `67`, AP50 `0.959`, team `1.000 (98)`, number `0.899 (0.971, 5; 69)` (`017b257`) | Identical (`0.739`, `0.713`, `0.766`, `0.864`, `0.766`, `67`, `0.959`, `1.000 (98)`, `0.899 (0.971, 5; 69)`) | Preserved dev-gold tracking, team, and number metrics |

---

## 5. Manager Oversight Note

This branch triggers **Manager Oversight** (`uv run scripts/check_pr_oversight.py --base main --head HEAD --strict`) and requires `@tk-o` approval under `docs/adr/2026-11-28-agent-github-identity.md` and `docs/adr/2026-11-28-security-scanners-and-verification-oversight.md`:

- **Protected security/governance files (`2ca7130`)**: `.github/CODEOWNERS`, `scripts/agent_identity.py`, `scripts/check_pr_oversight.py`, `scripts/security_digest.py`, `tests/test_pr_oversight.py`, `tests/test_security_policy.py`.
- **Dependency / remote-package files**: removal of `src/bga/remote/sam2_boxmask.py` (`6c4dd71`), plus addition of `hypothesis` in `pyproject.toml` / `uv.lock`.
- **Inline suppression diff line (`2ca7130`)**: `src/bga/pipeline.py:52` (`# noqa: S607  # git from PATH`, re-indented under `try:` with its inline rationale).
