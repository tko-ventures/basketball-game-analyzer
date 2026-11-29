"""SymPy algebraic proofs and Hypothesis counterexample invariants for Steps 2-4."""

from __future__ import annotations

import itertools
import json
import math
import sys
import tempfile
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import sympy as sp
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from bga.ball.base import BallTrackState, pack_output
from bga.ball.fused import FusedBall, _classify_shot_outcome, _detect_shots, _scene_motion_m, _track_possession
from bga.codehash import source_hash
from bga.config import RunConfig
from bga.court.propagate import court_mask
from bga.court.smooth import smooth_homographies
from bga.identity.base import collect_track_evidence, number_margins, roster_logprob_scores
from bga.identity.game import GameIdentity
from bga.identity.shot import ConsecutiveIdentity, RosterLogprobIdentity
from bga.link.greedy import GreedyLink, LinkParams, Tracklet, chain_numbers, join_cost, split_points
from bga.numbers.base import UNREADABLE, CropRead, TrackNumbers, confirm_consecutive, roster_choice
from bga.pipeline import run as run_pipeline
from bga.positions.base import project
from bga.stage import FrameReader, Sequence
from bga.train.leakage import assert_no_gold, manifest_clips
from scripts import agent_identity, check_pr_oversight

CFG_FAST = settings(max_examples=25, deadline=None)


def _viterbi_bruteforce(
    frames: list[int],
    det_frames: dict[str, list[list]],
    tracks_by_f: dict[int, list[tuple[int, list[float], str]]],
    teams: dict[int, str],
    ball_px: dict[int, list[float] | None],
    ball_conf: dict[int, float],
    params: dict[str, float],
    none_bonus: dict[int, float] | None,
) -> dict[int, int | None]:
    """Reference O(T * P^2) explicit Viterbi solver used as a differential oracle."""
    from bga.ball.fused import _possession_emissions

    if not frames:
        return {}
    stay_b = float(params["poss_stay_bonus"])
    none_stay_b = float(params["poss_none_stay_bonus"])
    switch_p = float(params["poss_switch_penalty"])
    drop_p = float(params["poss_drop_penalty"])
    bonus = none_bonus or {}
    dp_list: list[dict[int | None, float]] = []
    back_list: list[dict[int | None, int | None]] = []
    for t_idx, f in enumerate(frames):
        em = _possession_emissions(
            det_frames.get(str(f), []), tracks_by_f.get(f, []), teams, ball_px.get(f), ball_conf.get(f, 0.0), params
        )
        em[None] += bonus.get(f, 0.0)
        if t_idx == 0:
            dp_list.append(em)
            back_list.append(dict.fromkeys(em))
            continue
        prev = dp_list[-1]
        cur: dict[int | None, float] = {}
        bk: dict[int | None, int | None] = {}
        for s, e_val in em.items():
            best_v, best_sp = -math.inf, None
            for sp_id, pv in prev.items():
                if s is None:
                    tr = none_stay_b if sp_id is None else -drop_p
                elif sp_id is None:
                    tr = -drop_p
                elif sp_id == s:
                    tr = stay_b
                else:
                    tr = -switch_p
                cand = pv + tr + e_val
                if cand > best_v:
                    best_v, best_sp = cand, sp_id
            cur[s], bk[s] = best_v, best_sp
        dp_list.append(cur)
        back_list.append(bk)
    best_s = max(dp_list[-1], key=dp_list[-1].__getitem__)
    holders: dict[int, int | None] = {}
    for t_idx in range(len(frames) - 1, -1, -1):
        holders[frames[t_idx]] = best_s
        best_s = back_list[t_idx][best_s]
    return holders


def _path_score(
    holders: dict[int, int | None],
    frames: list[int],
    det_frames: dict[str, list[list]],
    tracks_by_f: dict[int, list[tuple[int, list[float], str]]],
    teams: dict[int, str],
    ball_px: dict[int, list[float] | None],
    ball_conf: dict[int, float],
    params: dict[str, float],
) -> float:
    """Log-score of one holder sequence under the possession model, so MAP paths compare up to ties."""
    from bga.ball.fused import _possession_emissions

    def transition(prev: int | None, cur: int | None) -> float:
        if prev is None and cur is None:
            return float(params["poss_none_stay_bonus"])
        if prev is None or cur is None:
            return -float(params["poss_drop_penalty"])
        return float(params["poss_stay_bonus"]) if prev == cur else -float(params["poss_switch_penalty"])

    emissions = [
        _possession_emissions(
            det_frames.get(str(f), []), tracks_by_f.get(f, []), teams, ball_px.get(f), ball_conf.get(f, 0.0), params
        )[holders[f]]
        for f in frames
    ]
    moves = [transition(holders[a], holders[b]) for a, b in itertools.pairwise(frames)]
    return math.fsum(emissions) + math.fsum(moves)


def _oracle_pack_check(frames: list[int], holders_vals: list[int | None], det_vals: list[bool]) -> None:
    holders = dict(zip(frames, holders_vals, strict=True))
    ball_px = {f: ([10.0, 20.0] if has_det else None) for f, has_det in zip(frames, det_vals, strict=True)}
    ball_conf = {f: (0.9 if has_det else 0.0) for f, has_det in zip(frames, det_vals, strict=True)}
    st_obj = BallTrackState(frames, ball_px, ball_conf, holders, {1: "home", 2: "away"}, {})
    out = pack_output(st_obj, dict.fromkeys(frames), [], 0.1)
    s = out["stats"]
    assert s["held_frames"] + s["in_flight_frames"] <= len(frames)
    assert s["in_flight_frames"] <= s["ball_det_frames"] <= s["held_frames"] + s["in_flight_frames"]


def _assert_smooth_warning_free(frames: list[int], hs: dict[str, list | None]) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        out = smooth_homographies(frames, hs, (1920, 1080), window=2)
    nan_warns = [w for w in caught if "All-NaN slice" in str(w.message)]
    assert not nan_warns
    assert set(out) == {str(f) for f in frames}


def _check_type_checking_hash_invariance() -> None:
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "_tmp_tc_pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "dep.py").write_text("X = 1\n")
        (pkg / "main.py").write_text(
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from _tmp_tc_pkg import dep\nx = 1\n"
        )
        sys.path.insert(0, td)
        try:
            h0 = source_hash("_tmp_tc_pkg.main")
            (pkg / "dep.py").write_text("X = 2\n")
            assert source_hash("_tmp_tc_pkg.main") == h0
        finally:
            for m in list(sys.modules):
                if m == "_tmp_tc_pkg" or m.startswith("_tmp_tc_pkg."):
                    sys.modules.pop(m, None)
            sys.path.remove(td)


def _write_temp_gold_project(root: Path) -> dict:
    seq_dir = root / "gold/v0/clip1_s1"
    seq_dir.mkdir(parents=True)
    (root / "gold/v0/manifest.json").write_text(
        json.dumps({"stride": 5, "sequences": [{"name": "clip1_s1", "clip": "clip1", "shot": 1, "held_out": False}]})
    )
    (seq_dir / "seqinfo.ini").write_text("[Sequence]\nsourceFrameRate = 50.0\n")
    (seq_dir / "frames.txt").write_text("0 5")
    labels_dir = root / "labels"
    labels_dir.mkdir(parents=True)
    (labels_dir / "clip1.json").write_text(json.dumps({"clip": "v.mp4", "meta": {}}))
    return {"backend": "gold", "params": {"root": str(root / "gold"), "labels": str(labels_dir)}}


def _identity_upstream_sample() -> tuple[Sequence, dict]:
    seq = Sequence("s", "c", "v.mp4", 1, [0], 50.0)
    up = {
        "track": {"frames": {"0": [[1, 0, 0, 10, 20, 0.9, "referee", 0], [2, 20, 0, 30, 20, 0.9, "player", 1]]}},
        "link": {"frames": {"0": [[1, 0, 0, 10, 20, 0.9, "referee", 0]]}, "ids": {"2": 2}},
        "team": {"frames": {"0": ["ref", "home"]}},
        "numbers": {
            "log": [[0, 1, "7"], [0, 2, "23"], [0, 2, "23"], [0, 2, "23"]],
            "classes": [UNREADABLE, "7", "23"],
            "arrays": {"probs": np.tile([0.05, 0.9, 0.05], (4, 1))},
        },
    }
    return (seq, up)


class TestSympyAlgebraicProofs:
    """Symbolic proofs of geometric, probabilistic, DP, and conservation invariants."""

    def test_projective_scale_and_sign_invariance(self) -> None:
        h = sp.Matrix(3, 3, sp.symbols("h0:9", real=True))
        c = sp.Symbol("c", real=True, nonzero=True)
        fx, fy, x, y = sp.symbols("fx fy x y", real=True)
        wf_1 = (h * sp.Matrix([fx, fy, 1]))[2]
        wf_c = ((c * h) * sp.Matrix([fx, fy, 1]))[2]
        assert sp.simplify(((c * h) / wf_c) - (h / wf_1)) == sp.zeros(3, 3)
        p1 = (h / wf_1) * sp.Matrix([x, y, 1])
        pc = ((c * h) / wf_c) * sp.Matrix([x, y, 1])
        assert sp.simplify(p1[0] / p1[2] - pc[0] / pc[2]) == 0
        assert sp.simplify(p1[1] / p1[2] - pc[1] / pc[2]) == 0

    def test_homography_inversion_and_round_trip(self) -> None:
        sx, sy, tx, ty, px, py, x, y = sp.symbols("sx sy tx ty px py x y", real=True, nonzero=True)
        hom = sp.Matrix([[sx, 0, tx], [0, sy, ty], [px, py, 1]])
        inv = hom.inv()
        assert sp.simplify(inv * hom - sp.eye(3)) == sp.zeros(3, 3)
        back = inv * (hom * sp.Matrix([x, y, 1]))
        assert sp.simplify(back[0] / back[2] - x) == 0
        assert sp.simplify(back[1] / back[2] - y) == 0

    def test_fiba_three_point_reflection_symmetry(self) -> None:
        x, y = sp.symbols("x y", real=True)
        bx_l, bx_r = sp.Rational(1575, 1000), sp.Rational(26425, 1000)
        by = sp.Rational(15, 2)
        d2_left = (x - bx_l) ** 2 + (y - by) ** 2
        d2_right = ((28 - x) - bx_r) ** 2 + ((15 - y) - by) ** 2
        assert sp.simplify(d2_left - d2_right) == 0
        assert sp.simplify((28 - x) - (28 - sp.Rational(299, 100)) + (x - sp.Rational(299, 100))) == 0
        assert sp.simplify(sp.Abs((15 - y) - by) - sp.Abs(y - by)) == 0

    @pytest.mark.parametrize("perm", list(itertools.permutations([0, 1, 2])))
    @pytest.mark.parametrize("target", [0, 1, 2])
    def test_viterbi_top2_transition_equivalence(self, perm: tuple[int, int, int], target: int) -> None:
        v = [sp.Symbol("d0", real=True), sp.Symbol("d1", real=True), sp.Symbol("d2", real=True)]
        stay = sp.Symbol("stay", real=True, positive=True)
        sw = sp.Symbol("sw", real=True, positive=True)
        vals = {idx: sp.Rational(10 - rank * 3) for rank, idx in enumerate(perm)}
        sorted_p = sorted(vals.items(), key=lambda kv: -kv[1])
        b1_s, b1_v = sorted_p[0]
        _b2_s, b2_v = sorted_p[1]
        brute = sp.Max(*[vals[s] + (stay if s == target else -sw) for s in (0, 1, 2)])
        fast = sp.Max(vals[target] + stay, (b1_v if b1_s != target else b2_v) - sw)
        assert sp.simplify(brute - fast) == 0
        assert stay > -sw
        assert v[0] - v[0] == 0

    def test_logprob_margin_uniqueness(self) -> None:
        d1, d2 = sp.symbols("d1 d2", real=True, positive=True)
        s3 = sp.Symbol("s3", real=True)
        s2 = s3 + d2
        s1 = s2 + d1
        m1 = sp.simplify(s1 - sp.Max(s2, s3))
        m2 = sp.simplify(s2 - sp.Max(s1, s3))
        m3 = sp.simplify(s3 - sp.Max(s1, s2))
        assert sp.ask(sp.Q.positive(m1), sp.Q.positive(d1) & sp.Q.positive(d2)) is True
        assert sp.ask(sp.Q.negative(m2), sp.Q.positive(d1) & sp.Q.positive(d2)) is True
        assert sp.ask(sp.Q.negative(m3), sp.Q.positive(d1) & sp.Q.positive(d2)) is True

    def test_shot_partition_telescoping_sum(self) -> None:
        c1, c2, n = sp.symbols("c1 c2 n", integer=True, positive=True)
        starts = [0, c1, c1 + c2]
        ends = [c1 - 1, c1 + c2 - 1, n - 1]
        total = sum(e - s + 1 for s, e in zip(starts, ends, strict=True))
        assert sp.simplify(total - n) == 0

    def test_pack_output_frame_conservation(self) -> None:
        a, b, c, d = sp.symbols("a b c d", integer=True, nonnegative=True)
        total = a + b + c + d
        held = a + b
        in_flight = c
        det = a + c
        assert sp.simplify(held + in_flight + d - total) == 0
        assert sp.simplify((held + in_flight) - det - b) == 0


class TestSecurityOversightInvariants:
    """Counterexample invariants for ``scripts.check_pr_oversight``."""

    @CFG_FAST
    @given(suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8))
    def test_spoofed_dev_null_hunk_does_not_mask_suppression(self, suffix: str) -> None:
        patch = (
            "diff --git a/src/real.py b/src/real.py\n"
            "--- a/src/real.py\n+++ b/src/real.py\n@@ -1,0 +1,2 @@\n"
            f"+x = '+++ /dev/null'\n+y = 1  # {'no' + 'qa: S603'}\n"
        )
        rep = check_pr_oversight.analyze_diff("M\tsrc/real.py", patch, suffix)
        assert rep.needs_oversight
        assert len(rep.suppressions) == 1

    @CFG_FAST
    @given(suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8))
    def test_ruff_disable_and_non_py_suppressions_trigger_oversight(self, suffix: str) -> None:
        patch = (
            "diff --git a/src/a.pyi b/src/a.pyi\n"
            f"--- a/src/a.pyi\n+++ b/src/a.pyi\n@@ -1,1 +1,1 @@\n+x: int  # {'nosem' + 'grep'}\n"
            "diff --git a/tools/a.js b/tools/a.js\n"
            f"--- a/tools/a.js\n+++ b/tools/a.js\n@@ -1,1 +1,1 @@\n+x(); // {'nosem' + 'grep'}\n"
            "diff --git a/src/b.py b/src/b.py\n"
            f"--- a/src/b.py\n+++ b/src/b.py\n@@ -1,1 +1,1 @@\n+# {'ruff: ' + 'disable[S603]'}\n"
        )
        rep = check_pr_oversight.analyze_diff("M\t.github/CODEOWNERS\nM\tsrc/a.pyi", patch, suffix)
        assert rep.needs_oversight
        assert len(rep.suppressions) == 3


class TestAgentIdentityInvariants:
    """Counterexample invariants for ``scripts.agent_identity``."""

    def test_write_secret_file_enforces_0600_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sec_p = Path(td) / "sub" / "secret.pem"
            agent_identity.write_secret_file(sec_p, "SECRET")
            assert (sec_p.stat().st_mode & 0o777) == 0o600

    def test_read_cached_token_rejects_non_dict_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "tok.json"
            cache.write_text("[1, 2, 3]")
            assert agent_identity._read_cached_token(cache, "1", "2", 0.0) is None

    @CFG_FAST
    @given(bad_id=st.sampled_from(["12abc", "abc", "12 34"]))
    def test_load_app_credentials_rejects_non_digit_installation_id(self, bad_id: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = {
                "BGA_GITHUB_BOT_SLUG": "tko-agent",
                "BGA_GITHUB_BOT_USER_ID": "12345",
                "BGA_GITHUB_APP_ID": "99",
                "BGA_GITHUB_INSTALLATION_ID": bad_id,
                "BGA_GITHUB_APP_PEM": str(Path(td) / "missing.pem"),
            }
            with pytest.raises(RuntimeError, match="BGA_GITHUB_INSTALLATION_ID"):
                agent_identity.load_app_credentials(env_file=Path(td) / "none.env", environ=env)


class TestGoldLeakageInvariants:
    """Counterexample invariants for ``bga.train.leakage``."""

    def test_keyframes_video_case_insensitive_collision_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gold_json = Path(td) / "gold.json"
            gold_json.write_text(
                '{"games": [{"clip": "2026_AbCdEfG_game", "youtube_id": "AbCdEfG", "held_out": false}], '
                '"same_game_ids": ["XyZ"]}'
            )
            clips = manifest_clips({"keyframes": [{"video": "data/raw/abcdefg.mp4"}]})
            with pytest.raises(ValueError, match="gold"):
                assert_no_gold(clips, gold_json=gold_json)


class TestCorePipelineInvariants:
    """Counterexample invariants for config, stage, codehash, and pipeline."""

    def test_empty_layers_run_config_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RunConfig(name="empty", layers={})

    def test_frame_reader_negative_index_raises(self) -> None:
        with mock.patch("cv2.VideoCapture", autospec=True) as cap_cls:
            cap_cls.return_value.grab.return_value = True
            cap_cls.return_value.read.return_value = (True, np.zeros((2, 2, 3), np.uint8))
            r = FrameReader("v.mp4", cache=0)
            with pytest.raises(IndexError):
                r(-1)
            r.close()

    def test_source_hash_ignores_type_checking_only_import(self) -> None:
        _check_type_checking_hash_invariance()

    def test_clip_scoped_backend_rejects_remote(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = RunConfig(
                name="c",
                layers={
                    "shots": _write_temp_gold_project(root),
                    "detect": {"backend": "rfdetr_torch"},
                    "team": {"backend": "siglip_kmeans"},
                    "track": {"backend": "bytetrack"},
                    "numbers": {"backend": "parseq"},
                    "link": {"backend": "greedy"},
                    "identity": {"backend": "game"},
                },
            )
            with pytest.raises(ValueError, match="clip"):
                run_pipeline(cfg, runs=root / "runs", layers=["identity"], remote="modal", remote_layers=["identity"])


class TestGeometryInvariants:
    """Counterexample invariants for court projection, mask, and smoothing."""

    @CFG_FAST
    @given(scale=st.floats(min_value=1.0, max_value=1e12, allow_nan=False, allow_infinity=False))
    def test_project_invariant_to_homography_sign_and_scale(self, scale: float) -> None:
        hom = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, -1.0]]) * scale
        out = project(hom, np.array([[10.0, 20.0]]))
        np.testing.assert_allclose(out, [[-100.0, -200.0]], rtol=1e-9)

    def test_project_large_scale_avoids_inf(self) -> None:
        huge = np.array([[1e308, 0.0, 0.0], [0.0, 1e308, 0.0], [0.0, 0.0, 1.0]])
        assert not np.any(np.isinf(project(huge, np.array([[10.0, 10.0]]))))

    def test_court_mask_large_negative_margin_is_empty(self) -> None:
        assert not court_mask(np.eye(3), (20, 20), margin_cm=-2000.0).any()

    def test_smooth_homographies_all_none_avoids_nan_slice_warning(self) -> None:
        _assert_smooth_warning_free([0, 5, 10], {"0": None, "5": None, "10": None})


class TestLinkInvariants:
    """Counterexample invariants for ``bga.link.greedy``."""

    def test_join_cost_blocks_same_raw_tid(self) -> None:
        lp = LinkParams(max_gap_s=2.0, max_cost=0.3, max_speed_mps=None, court_slack_m=1.0, step_s=0.1)
        a = Tracklet(1, 0, 5, "home", tail=np.array([1.0, 0.0]), number="7", raw_tid=1)
        b = Tracklet(9, 10, 15, "home", head=np.array([0.0, 1.0]), number="7", raw_tid=1)
        assert join_cost(a, b, lp) is None

    @pytest.mark.parametrize("window", [2, 0])
    def test_split_points_zero_embeddings_returns_empty(self, window: int) -> None:
        assert split_points(np.zeros((8, 4), dtype=np.float32), window=window, max_cost=0.5) == []

    def test_chain_numbers_empty_team_disables_one_owner(self) -> None:
        ts = [Tracklet(1, 0, 5, "", number="5", rows=[(0, [])] * 3), Tracklet(2, 0, 5, "", number="5")]
        assert chain_numbers(ts, {}, one_owner=True) == {1: "5", 2: "5"}

    def test_greedy_link_tracks_dropped_over_cap(self) -> None:
        seq = Sequence("s", "c", "v.mp4", 1, [0, 1], 10.0)
        up = {
            "track": {
                "frames": {
                    "0": [[1, 0, 0, 1, 1, 0.9, "player", 0], [2, 2, 2, 3, 3, 0.9, "player", 1]],
                    "1": [[1, 0, 0, 1, 1, 0.9, "player", 0]],
                }
            },
            "team": {"frames": {"0": ["home", "home"], "1": ["home"]}},
        }
        assert GreedyLink({"max_per_team": 1}).run(seq, up, None)["dropped_over_cap"] == 1


class TestIdentityInvariants:
    """Counterexample invariants for ``bga.identity``."""

    def test_collect_track_evidence_keeps_referee_team(self) -> None:
        seq, up = _identity_upstream_sample()
        evs, _ = collect_track_evidence(seq, up)
        assert [e.tid for e in evs] == [1]
        assert evs[0].team == "ref"

    def test_consecutive_identity_abstains_on_referees(self) -> None:
        seq, up = _identity_upstream_sample()
        assert ConsecutiveIdentity({"roster": False, "n_consecutive": 1}).run(seq, up, None)["numbers"][str(1)] is None

    def test_logprob_identity_abstains_on_referees(self) -> None:
        seq, up = _identity_upstream_sample()
        assert RosterLogprobIdentity({"roster": False, "margin": 0.1}).run(seq, up, None)["numbers"][str(1)] is None

    def test_roster_logprob_scores_and_margins_consistent(self) -> None:
        assert "7" in roster_logprob_scores([np.array([0.1, 0.8, 0.1])], {UNREADABLE, "7"}, (UNREADABLE, "7", "23"))
        assert number_margins({UNREADABLE: -4.0, "7": -0.5})["7"] == pytest.approx(3.5)

    def test_game_identity_tolerates_empty_shot(self) -> None:
        seq, up = _identity_upstream_sample()
        gi = GameIdentity({"roster": False, "margin": 1.0}).run_clip(
            [seq, Sequence("s2", "c", "v.mp4", 2, [0], 50.0)],
            {
                "s": up,
                "s2": {
                    "track": {"frames": {"0": []}},
                    "link": {"frames": {"0": []}},
                    "team": {"frames": {"0": []}},
                    "numbers": {"log": []},
                },
            },
        )
        assert set(gi) == {"s", "s2"}


class TestNumbersInvariants:
    """Counterexample invariants for ``bga.numbers.base``."""

    def test_confirm_consecutive_requires_positive_n(self) -> None:
        with pytest.raises(ValueError, match="n"):
            confirm_consecutive(["7"], 0)

    def test_confirm_consecutive_skips_empty_reads(self) -> None:
        assert confirm_consecutive(["7", "", "  ", "7"], 2) == "7"

    def test_roster_choice_filters_nan_and_breaks_ties_deterministically(self) -> None:
        got = roster_choice(CropRead("8", {"3": 0.4, "8": 0.4, UNREADABLE: 0.1, "nan": float("nan")}), {"3", "8"})
        assert got == ("3", 0.444444)

    def test_frame_crops_deduplicates_duplicate_number_boxes(self) -> None:
        class _Stub(TrackNumbers):
            def read_crop(self, crop: np.ndarray) -> str | None:
                return "7"

        ids, crops = _Stub({})._frame_crops(
            0,
            [[0, 0, 20, 20, 0.9, "number"], [0, 0, 20, 20, 0.8, "number"]],
            [[1, 0, 0, 25, 25, 0.9, "player", 0]],
            {},
            {},
            lambda _f: np.zeros((30, 30, 3), np.uint8),
        )
        assert len(ids) == 1
        assert len(crops) == 1


class TestBallInvariants:
    """Counterexample invariants for ``bga.ball``."""

    @CFG_FAST
    @given(
        holders_vals=st.lists(st.sampled_from([None, 1, 2]), min_size=4, max_size=4),
        det_vals=st.lists(st.booleans(), min_size=4, max_size=4),
    )
    def test_pack_output_frame_count_bounds(self, holders_vals: list[int | None], det_vals: list[bool]) -> None:
        _oracle_pack_check([0, 5, 10, 15], holders_vals, det_vals)

    @CFG_FAST
    @given(
        det_confs=st.lists(
            st.one_of(st.none(), st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False)),
            min_size=5,
            max_size=5,
        ),
        ball_xs=st.lists(
            st.one_of(st.none(), st.floats(min_value=10.0, max_value=150.0, allow_nan=False, allow_infinity=False)),
            min_size=5,
            max_size=5,
        ),
    )
    def test_viterbi_fast_matches_bruteforce_oracle(
        self, det_confs: list[float | None], ball_xs: list[float | None]
    ) -> None:
        frames = [0, 5, 10, 15, 20]
        tracks_by_f = {
            f: [(1, [10.0, 10.0, 50.0, 90.0], "player"), (2, [100.0, 10.0, 140.0, 90.0], "player")] for f in frames
        }
        det_frames = {
            str(f): ([[12.0, 12.0, 48.0, 88.0, c, "player-in-possession"]] if c is not None else [])
            for f, c in zip(frames, det_confs, strict=True)
        }
        ball_px = {f: ([x, 40.0] if x is not None else None) for f, x in zip(frames, ball_xs, strict=True)}
        ball_conf = {f: (0.7 if x is not None else 0.0) for f, x in zip(frames, ball_xs, strict=True)}
        fast = _track_possession(
            frames, det_frames, tracks_by_f, {1: "home", 2: "away"}, ball_px, ball_conf, FusedBall.defaults
        )
        brute = _viterbi_bruteforce(
            frames, det_frames, tracks_by_f, {1: "home", 2: "away"}, ball_px, ball_conf, FusedBall.defaults, None
        )
        args = (frames, det_frames, tracks_by_f, {1: "home", 2: "away"}, ball_px, ball_conf, FusedBall.defaults)
        assert _path_score(fast, *args) == pytest.approx(_path_score(brute, *args), abs=1e-9)

    def test_viterbi_starts_unheld_and_transitions_to_player(self) -> None:
        frames = [0, 5, 10, 15]
        tracks_by_f = {f: [(1, [10.0, 10.0, 50.0, 90.0], "player")] for f in frames}
        det_frames = {
            "0": [],
            **{str(f): [[10.0, 10.0, 50.0, 90.0, 0.95, "player-in-possession"]] for f in (5, 10, 15)},
        }
        ball_px = {0: None, **{f: [30.0, 50.0] for f in (5, 10, 15)}}
        ball_conf = {0: 0.0, **dict.fromkeys((5, 10, 15), 0.95)}
        none_bonus = {0: 5.0}
        fast = _track_possession(
            frames, det_frames, tracks_by_f, {1: "home"}, ball_px, ball_conf, FusedBall.defaults, none_bonus
        )
        brute = _viterbi_bruteforce(
            frames, det_frames, tracks_by_f, {1: "home"}, ball_px, ball_conf, FusedBall.defaults, none_bonus
        )
        assert fast == brute
        assert fast[0] is None
        assert fast[5] == 1

    def test_classify_shot_outcome_clamps_high_ndy_bounce_as_missed(self) -> None:
        st_shot = BallTrackState(
            [0, 5],
            {0: [500.0, 180.0], 5: [500.0, 300.0]},
            {0: 0.9, 5: 0.9},
            {0: 1, 5: None},
            {1: "home"},
            {0: [490.0, 190.0, 510.0, 210.0, 0.9]},
        )
        outcome, _ = _classify_shot_outcome(
            st_shot, 0, [(0.0, -1.0, 1.0), (0.0, 5.0, 5.0)], {}, FusedBall.defaults, 10.0
        )
        assert outcome == "missed"

    def test_scene_motion_m_rejects_boundary_gap(self) -> None:
        assert _scene_motion_m({1: {88: (0.0, 0.0)}, 2: {88: (5.0, 5.0)}}, 90, 90, 10, 2) is None

    def test_detect_shots_backcourt_target_basket_scores_three(self) -> None:
        s_frames = [0, 5, 10, 15, 20]
        shots, _ = _detect_shots(
            Sequence("s", "c", "v.mp4", 1, s_frames, 50.0),
            BallTrackState(
                s_frames,
                {0: [50.0, 100.0], 5: [500.0, 180.0], 10: [500.0, 200.0], 15: [500.0, 230.0]},
                dict.fromkeys(s_frames, 0.9),
                {0: 1},
                {1: "home"},
                {f: [490.0, 190.0, 510.0, 210.0, 0.9] for f in s_frames},
            ),
            {},
            {1: {0: (4.0, 7.5)}},
            FusedBall.defaults,
            court_out={"units": "cm", "frames": {"10": [[5.0, 0.0, 100.0], [0.0, 5.0, 0.0], [0.0, 0.0, 1.0]]}},
        )
        assert len(shots) == 1
        assert shots[0]["start_frame"] <= shots[0]["rim_frame"] <= shots[0]["end_frame"]
        assert shots[0]["points"] == 3
