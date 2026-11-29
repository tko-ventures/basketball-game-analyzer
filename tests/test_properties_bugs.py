"""Property-based regression suite covering all 68 historical bug fixes (B01-B68)."""

from __future__ import annotations

import importlib
import importlib.metadata
import io
import itertools
import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import modal.exception
import numpy as np
import pytest
import typer
from hypothesis import given, settings
from hypothesis import strategies as st

from bga.ball.base import BallTrackState, interpolate_ball_2d, is_referee_track, match_box_to_track, pack_output
from bga.ball.fused import FusedBall, _detect_shots, _filter_ball_candidates, _is_free_throw, _track_ball
from bga.ball.skalski import SkalskiBall, _run_shot_tracker
from bga.cli import _apply_split, _require_provenance, _weights_cell
from bga.codehash import source_hash
from bga.config import LAYERS, SELECTION_PARAMS, RunConfig
from bga.court.propagate import COURT_CM, court_mask, court_to_image, landmarks
from bga.court.smooth import smooth_homographies
from bga.eval.ball import DEFAULT_RIM_TOL_S, SHOOTER_GT_GAP_FRAMES, _match_shots, _shooter_matches, score_events
from bga.eval.court import summarise as summarise_court
from bga.eval.holders import HolderOp, OpStatus, format_op, set_answer
from bga.eval.ingest import score_cameras
from bga.export.radar import RADAR_FOURCCS, _open_writer
from bga.identity.base import TrackEvidence, cluster_team_tracks, roster_logprob_scores
from bga.ingest.cuts import ffmpeg_frames
from bga.ingest.video import VideoShots
from bga.link.greedy import GreedyLink
from bga.numbers.base import UNREADABLE, CropRead, roster_choice, roster_numbers
from bga.paths import write_atomic
from bga.pipeline import (
    _load_upstreams,
    _write_meta,
    check_upstreams,
    code_keys,
    remote_summary,
    stale_sequences,
    write_output,
)
from bga.positions.base import clean_track_paths, project
from bga.remote.colab_train import _PollResult, _retry_transfer, _staging_tempdir, _wait_for_remote_training
from bga.remote.modal_runner import VOLUME_ENV, RemoteCallsFailedError, run_layer
from bga.stage import FrameReader, Sequence
from bga.team.siglip_kmeans import light_side
from bga.track.sam2_video import mask_rows
from bga.train.config import BaseWeights, ManifestSource, Platform, Recipe, TrainConfig
from bga.train.detect_data import _write_image, category_map
from bga.train.leakage import assert_no_gold, manifest_clips
from bga.train.run import _remote_exists, collect, invalidate_runs, wait, weight_files
from bga.types import DETECTION_CLASSES
from scripts import agent_gh, agent_git, check_pr_oversight, review_ops, run_gitleaks, security_digest, setup_github_app
from tests import test_security_policy
from tools.labeler import server as labeler_server
from tools.labeler import shotgold_api

ROOT = Path(__file__).resolve().parents[1]
CFG_FAST = settings(max_examples=25, deadline=None)
NONZERO_SCALE = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False).filter(
    lambda x: abs(x) > 1e-4
)


def _broadcast_h() -> np.ndarray:
    court = np.float64([[0, 0], [2800, 0], [2800, 1500], [0, 1500]])
    image = np.float64([[700, 300], [1220, 300], [1900, 900], [20, 900]])
    hom, _ = cv2.findHomography(image, court)
    return hom


def _low_camera_h() -> np.ndarray:
    img = np.float64([[1068, 378], [1010, 403], [455, 549], [25, 667], [228, 806], [1186, 556]])
    court = np.float64([[0, 0], [0, 90], [0, 995], [0, 1410], [330, 1410], [580, 505]])
    hom, _ = cv2.findHomography(img, court)
    return hom


def _verts_5() -> np.ndarray:
    return np.array([[0, 0], [COURT_CM[0], 0], [COURT_CM[0], COURT_CM[1]], [0, COURT_CM[1]], [1400, 750]], float)


def _pair_forbidden(ga: set[int], gb: set[int], covis: set[tuple[int, int]], confirmed: list[str | None]) -> bool:
    nums_a = {confirmed[k] for k in ga if confirmed[k] is not None}
    nums_b = {confirmed[k] for k in gb if confirmed[k] is not None}
    if nums_a and nums_b and nums_a != nums_b:
        return True
    return any((min(a, b), max(a, b)) in covis for a in ga for b in gb)


def _group_dist(ga: set[int], gb: set[int], embs: list[np.ndarray | None], linkage: str) -> float | None:
    ds = [float(1.0 - np.dot(embs[a], embs[b])) for a in ga for b in gb if embs[a] is not None and embs[b] is not None]
    if not ds:
        return None
    return max(ds) if linkage == "complete" else sum(ds) / len(ds)


def _oracle_cluster(
    tracks: list[TrackEvidence], confirmed: list[str | None], max_dist: float, linkage: str
) -> list[set[int]]:
    n = len(tracks)
    groups: list[set[int]] = [{i} for i in range(n)]
    embs = [t.embedding for t in tracks]
    covis = {
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if tracks[i].seq == tracks[j].seq and bool(tracks[i].frames & tracks[j].frames)
    }
    while True:
        best_pair: tuple[float, int, int] | None = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if _pair_forbidden(groups[i], groups[j], covis, confirmed):
                    continue
                d = _group_dist(groups[i], groups[j], embs, linkage)
                if d is not None and d <= max_dist and (best_pair is None or d < best_pair[0]):
                    best_pair = (d, i, j)
        if best_pair is None:
            break
        _, i, j = best_pair
        groups[i] |= groups[j]
        del groups[j]
    return groups


def _assert_finite_projection_contract(hom: np.ndarray, pts: np.ndarray) -> None:
    out = project(hom, pts)
    assert out.shape == (len(pts), 2)
    assert not np.any(np.isinf(out))
    scaled = project(-7.5 * hom, pts)
    assert not np.any(np.isinf(scaled))
    w_floor = float(hom[2, 0] * 960.0 + hom[2, 1] * 648.0 + hom[2, 2])
    if w_floor != 0.0 and np.all(np.isfinite(hom)):
        np.testing.assert_allclose(out, scaled, equal_nan=True, rtol=1e-9, atol=1e-9)


def _check_written_tiles(w: int, h: int, tiles: int | None) -> None:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    anns = [{"bbox": [20.0, 20.0, w / 2.0, h / 2.0], "category_id": 1}]
    with tempfile.TemporaryDirectory() as td:
        written = _write_image(img, Path(td), "frame.jpg", (w, h), anns, tiles)
        assert written
        for fn, tw, th, boxes in written:
            decoded = cv2.imread(str(Path(td) / fn))
            assert decoded is not None
            assert decoded.shape[:2] == (th, tw)
            assert all(0.0 <= b[0][0] <= tw and 0.0 <= b[0][1] <= th for b in boxes)


def _check_collect_commit(c0: str, c1: str) -> None:
    cfg = TrainConfig(
        name="p11",
        layer="detect",
        backend="rfdetr_torch",
        base_weights=BaseWeights(name="nano", url="https://example.com/w.pth", licence="Apache-2.0"),
        sources=[ManifestSource(kind="manifest", path="data/labels/detect/none.json", sha256="0" * 64)],
        recipe=Recipe(resolution=560, epochs=1, batch_size=2, lr=1e-4, select_on="val_map50"),
        platform=Platform(name="modal", gpu="L4"),
        package="rfdetr==1.12.1",
    )
    with tempfile.TemporaryDirectory() as td:
        fake_root = Path(td)
        res_bytes = json.dumps({"commit": c0, "platform": "modal", "gpu": "L4", "seconds": 1.0, "usd": 0.0}).encode()
        mapping = {
            "checkpoint_best_total.pth": b"ckpt",
            "metrics.csv": b"epoch,val_map50\n1,0.5\n",
            "result.json": res_bytes,
        }
        with (
            mock.patch("bga.train.run.ROOT", fake_root),
            mock.patch("bga.train.run._call_platform", return_value="modal"),
            mock.patch("bga.train.run._read_output", side_effect=lambda _c, _p, n: mapping[n]),
            mock.patch("bga.train.run._commit", return_value=c1),
            mock.patch("bga.train.run._maybe_drop_remote_weights"),
            mock.patch("bga.train.run._log_rows"),
        ):
            wdir = collect(cfg)
            tj = json.loads((wdir / "train.json").read_text())
            assert tj["commit"] == c0


def _assert_dag_invalidation(depth: int, target_branch: int) -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        wid = "detect/rfdetr_torch/demo@11111111"
        keep_dir = root / "clipB/detect/rfdetr_torch@99999999"
        keep_dir.mkdir(parents=True)
        (keep_dir / "meta.json").write_text(json.dumps({"layer_hash": "99999999", "entry": {"weights": "other@0"}}))
        prev_hash = None
        removed_expected: list[Path] = []
        for idx in range(depth):
            lh = f"aaaa000{idx}"
            d = root / f"clipA/l{idx}/b@{lh}"
            d.mkdir(parents=True)
            meta: dict[str, object] = {"layer_hash": lh}
            if idx == 0:
                meta["entry"] = {"weights": wid}
            elif idx <= target_branch:
                meta["upstream"] = {f"l{idx - 1}": prev_hash}
            else:
                meta["upstream"] = {"keep": "99999999"}
            (d / "meta.json").write_text(json.dumps(meta))
            if idx <= target_branch:
                removed_expected.append(d)
                prev_hash = lh
        assert sorted(invalidate_runs(wid, root)) == sorted(removed_expected)
        assert keep_dir.exists()


def _run_utf8_stream_check(text: str, cut_points: list[int]) -> None:
    raw = text.encode("utf-8")
    cuts = sorted({0, len(raw), *(c % (len(raw) + 1) for c in cut_points)})
    pieces = [raw[a:b] for a, b in itertools.pairwise(cuts)] or [b""]
    responses: list[_PollResult | Exception] = [subprocess.TimeoutExpired("colab", 1)]
    offset = 0
    for k, piece in enumerate(pieces):
        offset += len(piece)
        more = k + 1 < len(pieces)
        responses.append(
            _PollResult(
                state="running" if more else "done",
                offset=offset,
                chunk=piece,
                more=more,
                exit_code=0 if not more else None,
            )
        )

    def fake_exec(_sess: str, _code: str, timeout: float = 60.0, stream: bool = False) -> SimpleNamespace:
        del timeout, stream
        nxt = responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(stdout=nxt)

    out = io.StringIO()
    with (
        mock.patch("bga.remote.colab_train._exec_code", side_effect=fake_exec),
        mock.patch("bga.remote.colab_train._parse_poll_output", side_effect=lambda x: x),
        mock.patch("bga.remote.colab_train._session_alive", return_value=True),
        mock.patch("time.sleep"),
        mock.patch("sys.stdout", out),
    ):
        rc = _wait_for_remote_training("s1", timeout_s=100.0, poll_interval_s=0.0, max_poll_errors=5)
    assert rc == 0
    assert out.getvalue() == text


def _check_provenance_case(has_train_json: bool, use_pretrained: bool) -> None:
    wid = "pretrained:rf/x/1" if use_pretrained else "detect/rfdetr_torch/x@12345678"
    cfg = SimpleNamespace(layers={"detect": SimpleNamespace(weights=wid)})
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        if has_train_json and not use_pretrained:
            (root / wid).mkdir(parents=True)
            (root / wid / "train.json").write_text("{}")
        if not use_pretrained and not has_train_json:
            with pytest.raises(typer.BadParameter):
                _require_provenance(cfg, root)
        else:
            _require_provenance(cfg, root)


def _check_source_hash_mod(comment: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        mod_name = "_tmp_prop_b19_mod"
        p = Path(td) / f"{mod_name}.py"
        p.write_text('"""Mod doc."""\ndef fn() -> int:\n    return 1\n', encoding="utf-8")
        sys.path.insert(0, td)
        try:
            importlib.import_module(mod_name)
            h0 = source_hash(mod_name)
            p.write_text(
                f'"""Updated {comment}."""\ndef fn() -> int:\n    # {comment}\n    return 1\n', encoding="utf-8"
            )
            assert source_hash(mod_name) == h0
            p.write_text('"""Mod doc."""\ndef fn() -> int:\n    return 2\n', encoding="utf-8")
            assert source_hash(mod_name) != h0
        finally:
            sys.modules.pop(mod_name, None)
            sys.path.remove(td)


def _check_no_shots_in_upstream(layer: str) -> None:
    base_layers: dict[str, dict] = {
        "shots": {"backend": "gold"},
        "court": {"backend": "rfdetr_keypoint"},
        "detect": {"backend": "rfdetr_torch"},
        "team": {"backend": "siglip_kmeans"},
        "appearance": {"backend": "reid"},
        "track": {"backend": "bytetrack"},
        "numbers": {"backend": "parseq"},
        "link": {"backend": "greedy"},
        "identity": {"backend": "shot"},
        "positions": {"backend": "bbox_bottom"},
        "ball": {"backend": "fused"},
    }
    cfg = RunConfig(name="all", layers=base_layers)
    seq = Sequence("c_s1", "c", "v.mp4", 1, [0], 50.0)
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td)
        for u in LAYERS[layer]:
            if u != "shots":
                write_output(cfg.run_dir(runs, "c", u) / "c_s1.json", {"frames": {}})
        assert "shots" not in _load_upstreams(cfg, runs, seq, layer)


def _check_remote_streaming(n_jobs: int, fail_mask: list[bool]) -> None:
    seqs = [Sequence(f"c_s{i}", "c", f"v{i}.mp4", i, [0], 50.0) for i in range(n_jobs)]
    failed_expected = {i for i in range(n_jobs) if fail_mask[i]}
    delivered: list[int] = []

    def fake_starmap(args: list, order_outputs: bool = False, return_exceptions: bool = True) -> list:
        del order_outputs, return_exceptions
        return [
            RuntimeError(f"fail {i}") if i in failed_expected else {"remote": {"job": i, "seconds": 1.0, "usd": 0.01}}
            for i in reversed(range(len(args)))
        ]

    fake_fn = mock.MagicMock()
    fake_fn.starmap.side_effect = fake_starmap
    with (
        mock.patch("bga.remote.modal_runner.run_sequence", fake_fn),
        mock.patch("bga.remote.modal_runner.modal.enable_output"),
        mock.patch("bga.remote.modal_runner.app.run"),
        mock.patch("bga.remote.modal_runner.upload_clips"),
        mock.patch("bga.remote.modal_runner.upload_weights"),
        mock.patch("bga.remote.modal_runner.log_costs"),
    ):
        if failed_expected:
            with pytest.raises(RemoteCallsFailedError):
                run_layer(
                    "detect",
                    {"backend": "rfdetr_torch"},
                    seqs,
                    [{}] * n_jobs,
                    None,
                    on_result=lambda i, _o: delivered.append(i),
                )
        else:
            run_layer(
                "detect",
                {"backend": "rfdetr_torch"},
                seqs,
                [{}] * n_jobs,
                None,
                on_result=lambda i, _o: delivered.append(i),
            )
    assert set(delivered) == set(range(n_jobs)) - failed_expected


def _verify_reader_sequence(indices: list[int], max_skip: int) -> None:
    class _FakeCap:
        def __init__(self, n: int) -> None:
            self.n, self.pos, self.seeks = n, 0, 0

        def set(self, _prop: int, pos: int) -> bool:
            self.pos = pos
            self.seeks += 1
            return True

        def grab(self) -> bool:
            if self.pos >= self.n:
                return False
            self.pos += 1
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self.pos >= self.n:
                return False, None
            img = np.full((4, 4, 3), self.pos, dtype=np.uint8)
            self.pos += 1
            return True, img

        def release(self) -> None:
            pass

    with mock.patch("cv2.VideoCapture", return_value=_FakeCap(10)):
        reader = FrameReader("v.mp4", cache=2, max_skip=max_skip)
    try:
        for idx in indices:
            if idx >= 10:
                with pytest.raises(IndexError):
                    reader(idx)
            else:
                assert int(reader(idx)[0, 0, 0]) == idx
        assert int(reader(0)[0, 0, 0]) == 0
    finally:
        reader.close()


def _check_light_side(home_kit: str, away_kit: str) -> None:
    meta = {"home": {"kit": home_kit}, "away": {"kit": away_kit}}
    lights = [side for side, k in (("home", home_kit), ("away", away_kit)) if k == "light"]
    if len(lights) == 1:
        assert light_side(meta) == lights[0]
    else:
        with pytest.raises(ValueError, match="light"):
            light_side(meta)


def _check_apply_split(held_out: bool, all_splits: bool) -> None:
    video_cfg = RunConfig(name="v", layers={"shots": {"backend": "video"}})
    gold_cfg = RunConfig(name="g", layers={"shots": {"backend": "gold"}})
    _apply_split(gold_cfg, held_out, all_splits)
    assert "held_out" in gold_cfg.layers["shots"].params
    if held_out or all_splits:
        with pytest.raises(typer.BadParameter):
            _apply_split(video_cfg, held_out, all_splits)
    else:
        _apply_split(video_cfg, False, False)
        assert "held_out" not in video_cfg.layers["shots"].params


def _check_open_writer(mask: list[bool]) -> None:
    created: list[mock.MagicMock] = []

    def fake_writer(*_a: object) -> mock.MagicMock:
        w = mock.MagicMock()
        w.isOpened.return_value = mask[len(created)]
        created.append(w)
        return w

    with (
        mock.patch("cv2.VideoWriter", side_effect=fake_writer),
        mock.patch("cv2.VideoWriter_fourcc", return_value=0),
    ):
        if any(mask):
            got = _open_writer(Path("out.mp4"), 25.0, (64, 48))
            assert got is created[mask.index(True)]
            assert all(w.release.called for w in created[: mask.index(True)])
        else:
            with pytest.raises(RuntimeError, match="codec"):
                _open_writer(Path("out.mp4"), 25.0, (64, 48))
            assert all(w.release.called for w in created)


def _check_bad_paths(bad: str) -> None:
    if bad:
        with pytest.raises(ValueError, match="bad queue name"):
            labeler_server.court_queue_path(Path("labels"), bad)
        with pytest.raises(ValueError, match="bad queue name"):
            labeler_server.box_queue_path(Path("labels"), bad)
    if not bad or any(c in bad for c in "/\\."):
        with pytest.raises(ValueError, match="bad sequence name"):
            shotgold_api.load_boxes(bad)


def _check_box_and_number_cas(stale_stamp: str | None) -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        rec = {
            "youtube_id": "y",
            "frame": 5,
            "status": "done",
            "boxes": [],
            "holder": None,
            "saved_at": "2026-11-29T10:00:00",
        }
        (d / labeler_server.BOX_QUEUE).write_text(json.dumps({"frames": [rec], "meta": {}}))
        with pytest.raises(ValueError, match="lacks holder"):
            labeler_server.save_box_frame(d, {"index": 0, "frame": {k: v for k, v in rec.items() if k != "holder"}})
        if stale_stamp != rec["saved_at"]:
            with pytest.raises(ValueError, match="changed after this page loaded"):
                labeler_server.save_box_frame(d, {"index": 0, "frame": {**rec, "saved_at": stale_stamp}})
        np_path = d / labeler_server.NUMBER_CROPS
        np_path.parent.mkdir()
        np_path.write_text(json.dumps({"crops": [{"id": "n1", "label": "7", "review": {"verdict": "ok", "at": "t1"}}]}))
        with pytest.raises(ValueError, match="review changed"):
            labeler_server.save_number_review(d, {"id": "n1", "verdict": "ok", "prev_at": "stale"})


def _check_holder_integrity(holder_id: int | None) -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        box = {"id": 42, "xyxy": [1, 2, 20, 40], "cls": "player-jump-shot"}
        rec = {"youtube_id": "y", "frame": 5, "status": "todo", "boxes": []}
        (d / labeler_server.BOX_QUEUE).write_text(json.dumps({"frames": [rec], "meta": {}}))
        payload = {"index": 0, "frame": {**rec, "status": "done", "boxes": [box], "holder": holder_id}}
        if holder_id == 999:
            with pytest.raises(ValueError, match="holder"):
                labeler_server.save_box_frame(d, payload)
        else:
            res = labeler_server.save_box_frame(d, payload)
            assert res["done"] == 1


def _check_all_ops_preserving_notes(notes: list[str], trailing: str) -> None:
    labels = {"identities": {"10": {"team": "home", "number": "", "name": "", "note": ""}}, "frames": {}}
    lines = ["clip demo"]
    for i, note in enumerate(notes):
        lines.append(f"note 10 {note}  # trailing-{i}-{trailing}")
    counts = review_ops.apply_ops(labels, lines)
    assert counts["note"] == len(notes)
    assert labels["identities"]["10"]["note"] == notes[-1]


def _check_noqa_and_pin(kind: str, reason: str | None, alias: str) -> None:
    marker = "#" + " noqa" if kind == "blanket" else "#" + " noqa: S603"
    suffix = f" ({reason})" if reason is not None else ""
    line = f"x = 1  {marker}{suffix}"
    expected_ok = reason is not None and len(reason.strip()) >= 3
    if reason == "()":
        line = f"x = 1  {'#' + ' noqa: S603 ()'}"
        expected_ok = False
    classified = check_pr_oversight._classify_noqa(line)
    assert classified is not None
    assert classified[1] is expected_ok
    src = f"import torch as {alias}\n{alias}.load('w.pt', weights_only=False)\n"
    assert test_security_policy._torch_load_violations_in_source(src, ROOT / "dummy.py")
    assert test_security_policy._is_pinned_requirement("pkg==1.2.3") is True
    assert test_security_policy._is_pinned_requirement("pkg==1.*") is False


class TestCourtGeometryBugProperties:
    """Properties covering historical court geometry and projection bugs B01-B07."""

    @CFG_FAST
    @given(scale=NONZERO_SCALE)
    def test_b01_homography_sign_and_scale_invariance(self, scale: float) -> None:
        hom = _broadcast_h()
        verts = _verts_5()
        wh = (1920, 1080)
        assert landmarks(scale * hom, verts, wh) == landmarks(hom, verts, wh)
        assert np.array_equal(court_mask(scale * hom, (1080, 1920)), court_mask(hom, (1080, 1920)))
        assert (court_to_image(scale * hom) @ [1400.0, 750.0, 1.0])[2] > 0

    @CFG_FAST
    @given(scale=NONZERO_SCALE)
    def test_b02_low_camera_partial_visibility_and_mask_safety(self, scale: float) -> None:
        hom = _low_camera_h() * scale
        to_img = court_to_image(hom)
        assert (to_img @ [2800.0, 1500.0, 1.0])[2] < 0
        assert (to_img @ [580.0, 505.0, 1.0])[2] > 0
        mask = court_mask(hom, (1080, 1920))
        assert mask.shape == (1080, 1920)
        assert mask.any()

    @CFG_FAST
    @given(scale=NONZERO_SCALE)
    def test_b03_court_labeller_clamping_and_transactional_sign(self, scale: float) -> None:
        html_text = (ROOT / "tools/labeler/static/court.html").read_text(encoding="utf-8")
        assert "function evPos(ev, clamp)" in html_text
        assert "evPos(ev, true)" in html_text
        assert "function usable(H, ref)" in html_text
        hom = _broadcast_h() * scale
        pt = hom @ np.array([960.0, 648.0, 1.0])
        court_pt = [float(pt[0] / pt[2]), float(pt[1] / pt[2]), 1.0]
        assert (court_to_image(hom, (960.0, 648.0)) @ court_pt)[2] > 0

    @CFG_FAST
    @given(shift=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False))
    def test_b04_degenerate_dlt_and_collinear_preservation(self, shift: float) -> None:
        html_text = (ROOT / "tools/labeler/static/court.html").read_text(encoding="utf-8")
        assert "function uncertainty(" in html_text
        assert "UNC_PX" in html_text
        collinear = [[1.0, 0.0, shift], [0.0, 0.0, 100.0], [0.0, 0.0, 1.0]]
        out = smooth_homographies([0, 5, 10], {"0": collinear, "5": collinear, "10": collinear}, (1920, 1080), window=1)
        assert out["5"] == collinear

    @CFG_FAST
    @given(
        diag=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        pts=st.lists(
            st.tuples(
                st.floats(min_value=-500.0, max_value=2500.0, allow_nan=False, allow_infinity=False),
                st.floats(min_value=-500.0, max_value=2500.0, allow_nan=False, allow_infinity=False),
            ),
            min_size=0,
            max_size=6,
        ),
    )
    def test_b05_project_singularity_and_scale_totality(self, diag: float, pts: list[tuple[float, float]]) -> None:
        hom = np.array([[diag, 0.0, 10.0], [0.0, diag, 20.0], [0.0, 1.0, -500.0]], dtype=np.float64)
        arr = np.array(pts, dtype=np.float64).reshape(-1, 2)
        _assert_finite_projection_contract(hom, arr)
        singular = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        assert np.all(np.isnan(project(singular, arr)))

    @CFG_FAST
    @given(
        n_frames=st.integers(min_value=1, max_value=14),
        jump_idx=st.integers(min_value=0, max_value=13),
        jump_m=st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    )
    def test_b06_clean_track_paths_total_on_short_and_jumpy_paths(
        self, n_frames: int, jump_idx: int, jump_m: float
    ) -> None:
        seq = Sequence("s", "c", "v.mp4", 0, [i * 5 for i in range(n_frames)], 50.0)
        xy = np.ones((n_frames, 1, 2), dtype=np.float64) * 5.0
        xy[jump_idx % n_frames, 0, 0] += jump_m
        tracks_out, uncleaned = clean_track_paths(seq, xy, [1], clean=True, smooth_window=9, min_jump_m=0.7)
        assert list(tracks_out) == ["1"]
        assert len(tracks_out["1"]) == n_frames
        assert uncleaned >= 0

    @CFG_FAST
    @given(
        all_v=st.lists(
            st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=10
        ),
        paint_v=st.lists(
            st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False), min_size=0, max_size=5
        ),
    )
    def test_b07_eval_court_json_closure_and_pretrained_weights_cell(
        self, all_v: list[float], paint_v: list[float]
    ) -> None:
        paint_val = paint_v[0] if paint_v else None
        rows = [{"hall": "A", "mapped": True, "median_m": v, "paint_m": paint_val} for v in all_v]
        summary = summarise_court(rows)
        assert json.loads(json.dumps(summary))["all"]["n"] == len(rows)
        assert "pretrained" in _weights_cell(None)
        assert "pretrained" in _weights_cell("pretrained:roboflow/x/6")


class TestDetectAndTrainBugProperties:
    """Properties covering detection schema, training data, and remote execution bugs B08-B18."""

    @CFG_FAST
    @given(unknown=st.lists(st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=3, max_size=8), max_size=4))
    def test_b08_rfdetr_category_map_drops_placeholder_and_uses_model_names(self, unknown: list[str]) -> None:
        cats = [
            {"id": 0, "name": "basketball"},
            *({"id": 100 + i, "name": name.upper()} for i, name in enumerate(DETECTION_CLASSES)),
            *({"id": 200 + i, "name": f"unk_{u}"} for i, u in enumerate(unknown)),
        ]
        cmap = category_map(cats)
        assert 0 not in cmap
        assert set(cmap.values()) == set(range(1, len(DETECTION_CLASSES) + 1))
        assert "self.model.class_names" in (ROOT / "src/bga/detect/rfdetr_torch.py").read_text(encoding="utf-8")

    @CFG_FAST
    @given(
        w=st.integers(min_value=240, max_value=480),
        h=st.integers(min_value=180, max_value=360),
        tiles=st.sampled_from([None, 2]),
    )
    def test_b09_detect_data_write_image_preserves_bounds(self, w: int, h: int, tiles: int | None) -> None:
        _check_written_tiles(w, h, tiles)

    @CFG_FAST
    @given(schema=st.sampled_from(["frames", "keyframes", "identities", "tracklets", "strays"]))
    def test_b10_gold_leakage_blocks_all_schemas_and_same_game_upload(self, schema: str) -> None:
        entry = {"clip": "2026_Fulq9md9DZc_alt"} if schema != "keyframes" else {"video": "data/raw/Fulq9md9DZc.mp4"}
        manifest = {"strays": {"s0": entry}} if schema == "strays" else {schema: [entry]}
        clips = manifest_clips(manifest)
        assert "Fulq9md9DZc" in "".join(clips)
        with pytest.raises(ValueError, match="gold"):
            assert_no_gold(clips)

    @CFG_FAST
    @given(
        c0=st.text(alphabet="0123456789abcdef", min_size=7, max_size=7),
        c1=st.text(alphabet="0123456789abcdef", min_size=7, max_size=7),
    )
    def test_b11_collect_records_launch_commit_not_current_head(self, c0: str, c1: str) -> None:
        _check_collect_commit(c0, c1)

    @CFG_FAST
    @given(exc_cls=st.sampled_from([OSError, RuntimeError, TimeoutError, KeyError]))
    def test_b12_remote_exists_propagates_non_notfound_errors(self, exc_cls: type[Exception]) -> None:
        with mock.patch("bga.remote.modal_train.vol") as vol_mock:
            vol_mock.listdir.side_effect = exc_cls("boom")
            with pytest.raises(exc_cls):
                _remote_exists("train/x/last.ckpt")
            vol_mock.listdir.side_effect = modal.exception.NotFoundError("missing")
            assert _remote_exists("train/x/last.ckpt") is False

    @CFG_FAST
    @given(depth=st.integers(min_value=2, max_value=4), branch=st.integers(min_value=0, max_value=2))
    def test_b13_invalidate_runs_transitive_closure_and_weight_files(self, depth: int, branch: int) -> None:
        _assert_dag_invalidation(depth, min(depth - 1, branch))
        wf = weight_files()
        assert wf[0] == "train.json"
        assert "metrics.csv" not in wf
        assert "result.json" not in wf

    @CFG_FAST
    @given(n_faults=st.integers(min_value=0, max_value=3))
    def test_b14_wait_survives_auth_and_timeout_errors(self, n_faults: int) -> None:
        cfg = TrainConfig(
            name="p14",
            layer="detect",
            backend="rfdetr_torch",
            base_weights=BaseWeights(name="nano", url="https://example.com/w.pth", licence="Apache-2.0"),
            sources=[ManifestSource(kind="manifest", path="m.json", sha256="0" * 64)],
            recipe=Recipe(resolution=560, epochs=1, batch_size=2, lr=1e-4),
            platform=Platform(name="modal", gpu="L4"),
            package="rfdetr==1.12.1",
        )
        side = [*([TimeoutError("slow")] * n_faults), {"gpu": "L4"}]
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "call.json").write_text(json.dumps({"platform": "modal", "call_id": "fc-1"}))
            fake_call = mock.MagicMock()
            fake_call.get.side_effect = side
            with (
                mock.patch("bga.train.run._work", return_value=work),
                mock.patch("modal.FunctionCall.from_id", return_value=fake_call),
                mock.patch("time.sleep"),
            ):
                assert wait(cfg, poll_s=1.0) == {"gpu": "L4"}

    def test_b15_modal_container_env_and_pins(self) -> None:
        assert not VOLUME_ENV["HF_HOME"].startswith("/data")
        assert not VOLUME_ENV["MODEL_CACHE_DIR"].startswith("/data")
        assert "bookworm" in (ROOT / "src/bga/remote/modal_runner.py").read_text(encoding="utf-8")
        assert "bookworm" in (ROOT / "src/bga/remote/modal_train.py").read_text(encoding="utf-8")

    @CFG_FAST
    @given(
        text=st.text(alphabet="abc123 →ł🏀\n", min_size=1, max_size=40),
        cuts=st.lists(st.integers(min_value=0, max_value=200), min_size=1, max_size=6),
    )
    def test_b16_colab_utf8_stream_tempdir_and_retry(self, text: str, cuts: list[int]) -> None:
        _run_utf8_stream_check(text, cuts)
        _check_missing_tmpdir_fallback()
        attempts = {"n": 0}
        with (
            mock.patch("bga.remote.colab_train._session_alive", return_value=True),
            mock.patch("time.sleep"),
        ):
            assert _retry_transfer("s1", "dl", lambda: _flaky_once(attempts), max_attempts=3, retry_delay_s=0.0) == "ok"

    @CFG_FAST
    @given(
        costs=st.lists(
            st.floats(min_value=0.001, max_value=20.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=5
        )
    )
    def test_b17_modal_spend_matches_exact_billing_sum(self, costs: list[float]) -> None:
        rows = [
            {
                "object_id": "ap-test123",
                "description": "bga-train",
                "interval_start": "2026-11-29",
                "resource": "GPU",
                "cost": c,
            }
            for c in costs
        ]
        buf = io.StringIO()
        with (
            mock.patch(
                "subprocess.run",
                side_effect=lambda cmd, **_kw: SimpleNamespace(
                    stdout="Total Cost: $1.00" if "summary" in cmd else json.dumps(rows)
                ),
            ),
            mock.patch.object(sys, "argv", ["modal_spend.py"]),
            mock.patch("sys.stdout", buf),
        ):
            runpy.run_path(str(ROOT / "scripts/modal_spend.py"), run_name="__main__")
        assert f"{sum(costs):8.3f}" in buf.getvalue()

    @CFG_FAST
    @given(has_train_json=st.booleans(), use_pretrained=st.booleans())
    def test_b18_require_provenance_enforces_train_json(self, has_train_json: bool, use_pretrained: bool) -> None:
        _check_provenance_case(has_train_json, use_pretrained)


def _check_missing_tmpdir_fallback() -> None:
    with (
        tempfile.TemporaryDirectory() as home_td,
        mock.patch.dict("os.environ", {"TMPDIR": "/nonexistent/deleted_dir"}),
        mock.patch("tempfile.tempdir", None),
        mock.patch("pathlib.Path.home", return_value=Path(home_td)),
        _staging_tempdir() as staged,
    ):
        assert Path(staged).is_dir()


def _flaky_once(attempts: dict[str, int]) -> str:
    attempts["n"] += 1
    if attempts["n"] == 1:
        raise subprocess.TimeoutExpired("colab", 1)
    return "ok"


class TestPipelineAndIOBugProperties:
    """Properties covering codehash, cache invalidation, atomicity, and FrameReader B19-B26."""

    @CFG_FAST
    @given(comment=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 _-", min_size=1, max_size=20))
    def test_b19_source_hash_comment_invariant_and_ast_sensitive(self, comment: str) -> None:
        _check_source_hash_mod(comment)

    @CFG_FAST
    @given(stale_idx=st.integers(min_value=0, max_value=2))
    def test_b20_check_upstreams_blocks_stale_upstream_laundering(self, stale_idx: int) -> None:
        cfg = RunConfig(
            name="u",
            layers={
                "shots": {"backend": "gold"},
                "detect": {"backend": "rfdetr_torch"},
                "track": {"backend": "bytetrack"},
            },
        )
        seqs = [Sequence(f"c_s{i}", "c", "v.mp4", i, [0], 50.0) for i in range(3)]
        keys = code_keys(cfg)
        with tempfile.TemporaryDirectory() as td:
            runs = Path(td)
            write_output(cfg.run_dir(runs, "c", "detect") / f"c_s{stale_idx}.json", {"frames": {}})
            meta = {"code": "deadbeef", "sequences": {f"c_s{stale_idx}": {"code": "deadbeef"}}}
            (cfg.run_dir(runs, "c", "detect") / "meta.json").write_text(json.dumps(meta))
            with pytest.raises(RuntimeError, match="other code"):
                check_upstreams(cfg, runs, seqs, "track", keys)

    @CFG_FAST
    @given(n_legacy=st.integers(min_value=1, max_value=3))
    def test_b21_legacy_outputs_stay_usable_after_keyed_write(self, n_legacy: int) -> None:
        _check_legacy_meta(n_legacy)

    @CFG_FAST
    @given(val=st.integers(min_value=0, max_value=999))
    def test_b22_atomic_write_and_subset_meta_union(self, val: int) -> None:
        cfg = RunConfig(name="atom", layers={"shots": {"backend": "gold"}})
        s1 = Sequence("c_s1", "c", "v.mp4", 1, [0], 50.0)
        s2 = Sequence("c_s2", "c", "v.mp4", 2, [0], 50.0)
        with tempfile.TemporaryDirectory() as td:
            runs = Path(td)
            target = cfg.run_dir(runs, "c", "shots") / "c_s1.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            with pytest.raises(OSError, match="disk full"):
                write_atomic(target, lambda _fh: (_ for _ in ()).throw(OSError("disk full")))
            assert not target.exists()
            write_output(target, {"val": val})
            write_output(cfg.run_dir(runs, "c", "shots") / "c_s2.json", {"val": val + 1})
            _write_meta(cfg, runs, "shots", [s1], 0.0, "code1111")
            _write_meta(cfg, runs, "shots", [s2], 0.0, "code1111")
            saved = json.loads((cfg.run_dir(runs, "c", "shots") / "meta.json").read_text())
            assert set(saved["sequences"]) == {"c_s1", "c_s2"}

    @CFG_FAST
    @given(layer=st.sampled_from([k for k in LAYERS if k != "shots"]))
    def test_b23_upstream_loader_never_reads_shots_file(self, layer: str) -> None:
        _check_no_shots_in_upstream(layer)

    @CFG_FAST
    @given(n_jobs=st.integers(min_value=1, max_value=5), fail_mask=st.lists(st.booleans(), min_size=5, max_size=5))
    def test_b24_remote_run_layer_streams_partial_results_before_raising(
        self, n_jobs: int, fail_mask: list[bool]
    ) -> None:
        _check_remote_streaming(n_jobs, fail_mask)

    @CFG_FAST
    @given(
        indices=st.lists(st.integers(min_value=0, max_value=12), min_size=1, max_size=8),
        max_skip=st.sampled_from([0, 2, 5]),
    )
    def test_b25_frame_reader_exact_parity_and_eof_recovery(self, indices: list[int], max_skip: int) -> None:
        _verify_reader_sequence(indices, max_skip)

    @CFG_FAST
    @given(
        sel_k=st.sampled_from(sorted(SELECTION_PARAMS)),
        sel_v=st.text(alphabet="abc123", min_size=1, max_size=6),
        stride=st.integers(min_value=2, max_value=10),
    )
    def test_b26_selection_params_excluded_from_hashes(self, sel_k: str, sel_v: str, stride: int) -> None:
        cfg1 = RunConfig(
            name="h1",
            layers={"shots": {"backend": "gold", "params": {"stride": 1}}, "detect": {"backend": "rfdetr_torch"}},
        )
        cfg2 = RunConfig(
            name="h2",
            layers={
                "shots": {"backend": "gold", "params": {"stride": 1, sel_k: sel_v}},
                "detect": {"backend": "rfdetr_torch"},
            },
        )
        cfg3 = RunConfig(
            name="h3",
            layers={"shots": {"backend": "gold", "params": {"stride": stride}}, "detect": {"backend": "rfdetr_torch"}},
        )
        assert cfg1.config_hash() == cfg2.config_hash()
        assert cfg1.layer_hash("detect") == cfg2.layer_hash("detect")
        assert cfg1.config_hash() != cfg3.config_hash()


def _check_legacy_meta(n_legacy: int) -> None:
    cfg = RunConfig(name="leg", layers={"shots": {"backend": "gold"}})
    legacy = [Sequence(f"c_s{i}", "c", "v.mp4", i, [0], 50.0) for i in range(n_legacy)]
    new_seq = Sequence("c_s99", "c", "v.mp4", 99, [0], 50.0)
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td)
        rdir = cfg.run_dir(runs, "c", "shots")
        for s in [*legacy, new_seq]:
            write_output(rdir / f"{s.name}.json", {"frames": [0]})
        (rdir / "meta.json").write_text(json.dumps({"layer": "shots"}))
        _write_meta(cfg, runs, "shots", [new_seq], 0.0, "newcode1")
        assert stale_sequences(cfg, runs, legacy, "shots", "newcode1") == []
        assert remote_summary({"legacy": {"legacy": True}, "loc": {"platform": "local"}}) is None


class TestTrackingIdentityBugProperties:
    """Properties covering team, track, linking, and jersey identity bugs B27-B33."""

    @CFG_FAST
    @given(home_kit=st.sampled_from(["light", "dark", ""]), away_kit=st.sampled_from(["light", "dark", ""]))
    def test_b27_light_side_requires_unique_light_kit(self, home_kit: str, away_kit: str) -> None:
        _check_light_side(home_kit, away_kit)

    @CFG_FAST
    @given(perm=st.permutations([1, 2, 3]))
    def test_b28_greedy_link_preserves_intra_frame_row_order(self, perm: list[int]) -> None:
        rows = [
            [tid, float(tid * 20), 0.0, float(tid * 20 + 10), 20.0, 0.9, "player", idx] for idx, tid in enumerate(perm)
        ]
        seq = Sequence("s", "c", "v.mp4", 1, [0], 10.0)
        up = {"track": {"frames": {"0": rows}}, "team": {"frames": {"0": ["home"] * len(rows)}}}
        out = GreedyLink({}).run(seq, up, None)
        assert [r[7] for r in out["frames"]["0"]] == [r[7] for r in rows]

    @CFG_FAST
    @given(low_score=st.floats(min_value=0.05, max_value=0.4), high_score=st.floats(min_value=0.6, max_value=0.99))
    def test_b29_mask_rows_picks_highest_score_over_closer_duplicate(self, low_score: float, high_score: float) -> None:
        dets = [[0.0, 0.0, 10.0, 20.0, low_score, "player"], [0.0, 0.0, 10.0, 18.0, high_score, "referee"]]
        assert mask_rows({1: [0.0, 0.0, 10.0, 20.0]}, dets, match_iou=0.5) == [
            [1, 0.0, 0.0, 10.0, 20.0, high_score, "referee", 1]
        ]

    @CFG_FAST
    @given(k_tracks=st.integers(min_value=2, max_value=7))
    def test_b30_clash_log_bounded_and_unique_pairs(self, k_tracks: int) -> None:
        emb = np.array([1.0, 0.0], dtype=np.float32)
        tracks = [TrackEvidence(f"s{i}", i, "home", boxes=5, frames={0}, embedding=emb) for i in range(k_tracks)]
        clusters, splits = cluster_team_tracks(tracks, [str(i + 1) for i in range(k_tracks)], max_dist=0.2)
        keys = [tuple(tuple(p) for p in sp["tracks"]) for sp in splits]
        assert len(clusters) == k_tracks
        assert len(keys) == len(set(keys))
        assert len(splits) <= k_tracks * (k_tracks - 1) // 2

    @CFG_FAST
    @given(
        n_tr=st.integers(min_value=2, max_value=6),
        linkage=st.sampled_from(["average", "complete"]),
        same_shot_mask=st.integers(min_value=0, max_value=63),
        seed=st.integers(min_value=0, max_value=100),
    )
    def test_b31_vectorised_clustering_matches_oracle_and_constraints(
        self, n_tr: int, linkage: str, same_shot_mask: int, seed: int
    ) -> None:
        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(n_tr, 4)).astype(np.float32)
        embs = raw / np.linalg.norm(raw, axis=1, keepdims=True).clip(min=1e-6)
        tracks = [
            TrackEvidence(
                "s0" if (same_shot_mask >> i) & 1 else f"s{i + 1}", i, "home", boxes=5, frames={0}, embedding=embs[i]
            )
            for i in range(n_tr)
        ]
        confirmed: list[str | None] = [str(i % 2) if i < 2 else None for i in range(n_tr)]
        got, _ = cluster_team_tracks(tracks, confirmed, max_dist=0.5, linkage=linkage)
        assert {frozenset(c) for c in got} == {
            frozenset(c) for c in _oracle_cluster(tracks, confirmed, max_dist=0.5, linkage=linkage)
        }

    @CFG_FAST
    @given(entries=st.lists(st.sampled_from([None, 7, "23", "0"]), min_size=1, max_size=8))
    def test_b32_roster_numbers_excludes_null_entries(self, entries: list[str | int | None]) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "team.json").write_text(
                json.dumps({"seasons": {"2025/26": {"players": [{"number": v} for v in entries]}}})
            )
            got = roster_numbers({"season": "2025/26", "home": {"roster": "team"}}, "home", Path(td))
            assert "None" not in got
            assert "" not in got
            assert got == {str(v) for v in entries if v is not None}

    @CFG_FAST
    @given(u_prob=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False))
    def test_b33_roster_choice_and_logprob_abstain_on_unreadable_tie(self, u_prob: float) -> None:
        chosen, _ = roster_choice(CropRead("3", {UNREADABLE: u_prob, "3": u_prob, "99": 1.0}), {"3", "8"})
        assert chosen is None
        assert roster_logprob_scores([np.array([0.45, 0.45, 0.1])], {"3", "8"}, (UNREADABLE, "3", "8")) == {}


class TestBallAndEvalBallBugProperties:
    """Properties covering layer 7 ball tracking, shots, and eval-ball bugs B34-B45."""

    @CFG_FAST
    @given(gap=st.integers(min_value=8, max_value=20))
    def test_b34_multi_segment_ball_dp_recovers_all_segments(self, gap: int) -> None:
        frames = list(range(30 + gap))
        cands = {f: [(100.0 + f, 100.0, 0.9)] for f in (*range(5), *range(5 + gap, 10 + gap))}
        ball_px, _ = _track_ball(frames, cands, {}, {}, {}, {**FusedBall.defaults, "ball_max_gap_s": 0.4}, eff_fps=10.0)
        assert all(ball_px[f] is not None for f in (0, 4, 5 + gap, 9 + gap))

    @CFG_FAST
    @given(stride=st.sampled_from([1, 5]))
    def test_b35_stride_invariant_made_shot_window(self, stride: int) -> None:
        frames = list(range(0, 125, stride))
        seq = Sequence("s", "c", "v.mp4", 1, frames, 50.0)
        ball_px = {f: ([500.0, 160.0] if f < 25 else ([500.0, 200.0] if f < 45 else [500.0, 235.0])) for f in frames}
        rims = {f: [490.0, 190.0, 510.0, 210.0, 0.9] for f in frames}
        det_frames = {
            str(f): ([[492.0, 195.0, 508.0, 215.0, 0.9, "ball-in-basket"]] if 40 <= f <= 50 else []) for f in frames
        }
        shots, _ = _detect_shots(
            seq,
            BallTrackState(frames, ball_px, dict.fromkeys(frames, 0.9), {0: 1}, {1: "home"}, rims),
            det_frames,
            {1: {0: (4.0, 7.5)}},
            FusedBall.defaults,
        )
        assert len(shots) == 1
        assert shots[0]["outcome"] == "made"

    @CFG_FAST
    @given(rx=st.floats(min_value=-30.0, max_value=30.0, allow_nan=False, allow_infinity=False))
    def test_b36_static_filter_preserves_held_ball_drops_detached_fixture(self, rx: float) -> None:
        frames = list(range(20))
        rims = {f: [500.0, 200.0, 520.0, 220.0, 0.9] for f in frames}
        det_held = {str(f): [[510.0 + rx, 210.0, 518.0 + rx, 218.0, 0.8, "ball"]] for f in frames}
        tracks_held = {f: [(1, [480.0 + rx, 190.0, 540.0 + rx, 320.0], "player")] for f in frames}
        kept = _filter_ball_candidates(
            frames, det_held, rims, FusedBall.defaults, eff_fps=10.0, tracks_by_f=tracks_held, teams={1: "home"}
        )
        assert all(kept[f] for f in frames)
        det_fp = {
            str(f): [
                [510.0 + rx, 210.0, 518.0 + rx, 218.0, 0.5, "ball"],
                [100.0 + 10 * f, 400.0, 110.0 + 10 * f, 410.0, 0.9, "ball"],
            ]
            for f in frames
        }
        kept_fp = _filter_ball_candidates(
            frames, det_fp, rims, FusedBall.defaults, eff_fps=10.0, tracks_by_f={f: [] for f in frames}, teams={}
        )
        assert all(len(kept_fp[f]) == 1 and kept_fp[f][0][2] == 0.9 for f in frames)

    @CFG_FAST
    @given(ref_label=st.sampled_from(["ref", "referee"]))
    def test_b37_referee_never_gets_possession(self, ref_label: str) -> None:
        cls = "player" if ref_label == "ref" else "referee"
        assert is_referee_track(1, cls, {1: ref_label})
        assert match_box_to_track([0.0, 0.0, 50.0, 100.0], [(1, [0.0, 0.0, 50.0, 100.0], cls)], {1: ref_label}) is None

    @CFG_FAST
    @given(gap_len=st.integers(min_value=6, max_value=12))
    def test_b38_bounded_ball_interp_and_pack_output_in_flight(self, gap_len: int) -> None:
        frames = list(range(gap_len + 4))
        holders = {0: 1, **dict.fromkeys(range(1, gap_len + 2)), gap_len + 2: 2, gap_len + 3: None}
        pos_2d = interpolate_ball_2d(
            frames,
            holders,
            {1: {0: (2.0, 3.0)}, 2: {gap_len + 2: (6.0, 7.0)}},
            {},
            dict.fromkeys(frames),
            None,
            max_interp_frames=50,
            max_blind_frames=3,
        )
        assert all(pos_2d[f] is None for f in range(1, gap_len + 2))
        packed = pack_output(
            BallTrackState(frames, {0: None, 1: [50.0, 50.0]}, {0: 0.0, 1: 0.9}, {0: None, 1: None}, {}, {}),
            pos_2d,
            [],
            0.1,
        )
        assert packed["frames"]["0"]["in_flight"] is False
        assert packed["frames"]["1"]["in_flight"] is True

    @CFG_FAST
    @given(miss_offset=st.integers(min_value=1, max_value=6))
    def test_b39_skalski_missed_shot_has_null_rim_frame_and_eval_matches_start(self, miss_offset: int) -> None:
        frames = list(range(10 + miss_offset))
        det_frames = {str(f): ([[0, 0, 10, 10, 0.9, "player-jump-shot"]] if f < 2 else []) for f in frames}
        shots, _ = _run_shot_tracker(
            Sequence("s", "c", "v.mp4", 1, frames, 10.0),
            BallTrackState(frames, dict.fromkeys(frames), dict.fromkeys(frames, 0.0), dict.fromkeys(frames), {}, {}),
            det_frames,
            {},
            {**SkalskiBall.defaults, "reset_s": 0.2, "min_start_s": 0.2},
        )
        assert len(shots) == 1
        assert shots[0]["rim_frame"] is None
        assert _match_shots(
            [{"rim_frame": 15, "release_frame": 0}], [{"start_frame": 0, "rim_frame": None, "end_frame": 9}], 5
        ) == [(0, 0)]

    def test_b40_skalski_import_does_not_load_sports(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, bga.ball.skalski; assert 'sports' not in sys.modules"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    @CFG_FAST
    @given(extra_f=st.integers(min_value=50, max_value=200))
    def test_b41_eval_ball_ignores_unverified_and_requires_argmax_shooter(self, extra_f: int) -> None:
        gold = [
            {"sequence": "v1", "rim_frame": 20, "outcome": "made", "shooter_gt_tid": 1},
            {"sequence": "unv", "rim_frame": extra_f, "outcome": "missed", "shooter_gt_tid": 1},
        ]
        res = score_events(
            {"v1": {"shots": [{"rim_frame": 20, "outcome": "made"}]}, "unv": {"shots": []}},
            {},
            gold,
            verified_sequences={"v1"},
        )
        assert res["shot_gt"] == 1
        assert res["shot_f1"] == 1.0
        assert not _shooter_matches(
            {"rim_frame": 20, "shooter_gt_tid": 1},
            {"start_frame": 10, "shooter_track_id": 99},
            {"10": [[99, 15.0, 0.0, 60.0, 50.0]]},
            {10: [(1, 0.0, 0.0, 20.0, 50.0), (2, 18.0, 0.0, 60.0, 50.0)]},
        )

    @CFG_FAST
    @given(pick=st.sampled_from(["closest", "first"]))
    def test_b42_shot_rim_pick_keeps_outcome_and_shooter_invariant(self, pick: str) -> None:
        frames = [0, 5, 10, 15, 20, 25]
        seq = Sequence("s", "c", "v.mp4", 1, frames, 50.0)
        ball_px = {
            0: [500.0, 250.0],
            5: [500.0, 170.0],
            10: [500.0, 195.0],
            15: [500.0, 200.0],
            20: [500.0, 225.0],
            25: [500.0, 240.0],
        }
        state = BallTrackState(
            frames,
            ball_px,
            dict.fromkeys(frames, 0.9),
            {0: 1},
            {1: "home"},
            {f: [490.0, 190.0, 510.0, 210.0, 0.9] for f in frames},
        )
        base_s, _ = _detect_shots(
            seq, state, {}, {1: {0: (4.0, 7.5)}}, {**FusedBall.defaults, "shot_rim_pick": "closest"}
        )
        picked_s, _ = _detect_shots(seq, state, {}, {1: {0: (4.0, 7.5)}}, {**FusedBall.defaults, "shot_rim_pick": pick})
        assert len(base_s) == len(picked_s) == 1
        assert picked_s[0]["outcome"] == base_s[0]["outcome"]
        assert picked_s[0]["shooter_track_id"] == base_s[0]["shooter_track_id"]

    @CFG_FAST
    @given(seq_start=st.integers(min_value=50, max_value=65))
    def test_b43_free_throw_boundary_clamping(self, seq_start: int) -> None:
        still = {t: {f: (float(t), 3.0) for f in range(seq_start, 100, 5)} for t in range(5)}
        params = {
            **FusedBall.defaults,
            "ft_scene_still_m": 0.45,
            "ft_scene_window_s": 1.5,
            "ft_scene_min_window_s": 0.5,
        }
        assert _is_free_throw({"start_frame": 95}, still, 60.0, params, seq_start=seq_start) is True

    @CFG_FAST
    @given(delta=st.integers(min_value=1, max_value=SHOOTER_GT_GAP_FRAMES))
    def test_b44_eval_ball_shooter_bridges_airborne_gt_dropout(self, delta: int) -> None:
        tracks = {str(f): [[9, 10.0, 10.0, 50.0, 90.0]] for f in range(100, 100 + SHOOTER_GT_GAP_FRAMES + 1)}
        assert _shooter_matches(
            {"rim_frame": 120, "shooter_gt_tid": 1},
            {"start_frame": 100, "shooter_track_id": 9},
            tracks,
            {100 + delta: [(1, 10.0, 10.0, 50.0, 90.0)]},
        )

    @CFG_FAST
    @given(fps=st.sampled_from([25.0, 50.0, 60.0]))
    def test_b45_eval_ball_tolerance_scales_with_fps(self, fps: float) -> None:
        tol = round(DEFAULT_RIM_TOL_S * fps)
        gt = [{"sequence": "s", "rim_frame": 100, "outcome": "made"}]
        in_tol = score_events(
            {"s": {"shots": [{"rim_frame": 100 + tol, "outcome": "made"}]}},
            {},
            gt,
            verified_sequences={"s"},
            fps_by_seq={"s": fps},
        )
        out_tol = score_events(
            {"s": {"shots": [{"rim_frame": 100 + tol + 1, "outcome": "made"}]}},
            {},
            gt,
            verified_sequences={"s"},
            fps_by_seq={"s": fps},
        )
        assert in_tol["shot_f1"] == 1.0
        assert out_tol["shot_f1"] == 0.0


class TestIngestAndExportBugProperties:
    """Properties covering Layer 0 ingest and radar export bugs B46-B50."""

    @CFG_FAST
    @given(name=st.text(alphabet="abc123", min_size=1, max_size=8))
    def test_b46_ffmpeg_frames_separates_missing_video_and_missing_ffmpeg(self, name: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / f"{name}.mp4"
            with mock.patch("shutil.which", return_value=None), pytest.raises(FileNotFoundError):
                list(ffmpeg_frames(missing))
            present = Path(td) / f"real_{name}.mp4"
            present.write_bytes(b"mp4")
            with mock.patch("shutil.which", return_value=None), pytest.raises(RuntimeError, match="ffmpeg"):
                list(ffmpeg_frames(present))

    @CFG_FAST
    @given(held_out=st.booleans(), all_splits=st.booleans())
    def test_b47_apply_split_conforms_to_shots_backend_schema(self, held_out: bool, all_splits: bool) -> None:
        _check_apply_split(held_out, all_splits)

    def test_b48_video_shots_default_cuts_omission_safe(self) -> None:
        assert VideoShots({}).p["cuts"] == VideoShots({"cuts": dict(VideoShots.defaults["cuts"])}).p["cuts"]

    def test_b49_eval_ingest_passes_all_shots_evaluates_only_tagged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            labels = Path(td)
            (labels / "clip_1.json").write_text(
                json.dumps({
                    "clip": "v.mp4",
                    "shots": [{"start": 0, "end": 5, "camera": "central"}, {"start": 10, "end": 15, "camera": ""}],
                })
            )
            seen_counts: list[int] = []

            class _Cam:
                def load(self) -> None:
                    pass

                def unload(self) -> None:
                    pass

                def score_shots(self, frames: list) -> list[float]:
                    seen_counts.append(len(frames))
                    return [0.9] * len(frames)

            with (
                mock.patch("bga.eval.ingest.split_clips", return_value=["clip_1"]),
                mock.patch(
                    "bga.eval.ingest.read_shot_frames",
                    side_effect=lambda _c, shots, _s: [[i] for i in range(len(shots))],
                ),
                mock.patch("bga.eval.ingest.make_component", return_value=_Cam()),
            ):
                scores = score_cameras([{"backend": "siglip_game", "params": {}}], samples=1, labels=labels)
            assert seen_counts == [2]
            assert scores[0].shots == 1
            assert scores[0].acc == 1.0

    @CFG_FAST
    @given(mask=st.lists(st.booleans(), min_size=len(RADAR_FOURCCS), max_size=len(RADAR_FOURCCS)))
    def test_b50_open_writer_releases_failures_and_falls_back(self, mask: list[bool]) -> None:
        _check_open_writer(mask)


class TestLabelerAndToolingBugProperties:
    """Properties covering labeller, review ops, holders, and build hygiene B51-B61."""

    @CFG_FAST
    @given(ws=st.sampled_from([" ", "\u00a0", "\u2009"]))
    def test_b51_teams_from_title_unicode_whitespace_and_interior_I(self, ws: str) -> None:
        home, away = labeler_server.teams_from_title(f"SKRÓT{ws}|{ws}DZIKI{ws}WARSZAWA{ws}-{ws}LEGIA{ws}II{ws}WARSZAWA")
        assert "Dziki" in home
        assert "LEGIA" in away
        assert "II" in away

    @CFG_FAST
    @given(seg=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=1, max_size=8))
    def test_b52_safe_path_allows_in_repo_and_blocks_traversal(self, seg: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            target = Path(td) / "real"
            target.mkdir(parents=True)
            repo.mkdir(parents=True)
            (repo / "raw").symlink_to(target)
            with mock.patch.object(labeler_server, "REPO", repo):
                assert labeler_server.safe_path(f"raw/{seg}.mp4") == repo / f"raw/{seg}.mp4"
                with pytest.raises(PermissionError):
                    labeler_server.safe_path(f"../outside/{seg}.mp4")

    @CFG_FAST
    @given(bad=st.sampled_from(["", "../x", "a/b", "a\\b", ".hidden", "Upper"]))
    def test_b53_queue_and_cache_paths_reject_traversal(self, bad: str) -> None:
        _check_bad_paths(bad)

    @CFG_FAST
    @given(stale_stamp=st.sampled_from(["1999-01-01T00:00:00", None]))
    def test_b54_box_and_number_queues_enforce_cas_and_schema(self, stale_stamp: str | None) -> None:
        _check_box_and_number_cas(stale_stamp)

    @CFG_FAST
    @given(holder_id=st.sampled_from([None, 42, 999]))
    def test_b55_box_frame_holder_referential_integrity(self, holder_id: int | None) -> None:
        _check_holder_integrity(holder_id)

    def test_b56_boxes_ui_requires_alt_to_drag_selected_box(self) -> None:
        html_text = (ROOT / "tools/labeler/static/boxes.html").read_text(encoding="utf-8")
        assert "ev.altKey" in html_text
        assert "S.fr.holder = b.id" in html_text

    def test_b57_numbers_ui_is_blind_to_gold_track_number(self) -> None:
        html_text = (ROOT / "tools/labeler/static/numbers.html").read_text(encoding="utf-8")
        assert "track_number" not in html_text
        assert "gold_number" not in html_text

    @CFG_FAST
    @given(note=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ", min_size=1, max_size=20))
    def test_b58_holders_set_answer_preserves_first_note(self, note: str) -> None:
        clean_note = note.strip() or "note"
        with tempfile.TemporaryDirectory() as td:
            ops_p = Path(td) / "holders.ops.txt"
            ops_p.write_text(format_op("yt1", 10, HolderOp(None, OpStatus.FLAGGED, clean_note)) + "\n")
            set_answer("yt1", 10, 2, path=ops_p)
            set_answer("yt1", 10, 3, path=ops_p)
            assert f"# {clean_note}" in ops_p.read_text()

    @CFG_FAST
    @given(
        notes=st.lists(st.from_regex(r"[a-z]+ #[0-9]{1,2}", fullmatch=True), min_size=1, max_size=3),
        trailing=st.text(alphabet="abc", min_size=1, max_size=5),
    )
    def test_b59_review_ops_keeps_single_hash_in_notes(self, notes: list[str], trailing: str) -> None:
        _check_all_ops_preserving_notes(notes, trailing)

    @CFG_FAST
    @given(has_frames=st.booleans())
    def test_b60_save_labels_guards_empty_exports_and_coach_tabs(self, has_frames: bool) -> None:
        with tempfile.TemporaryDirectory() as td:
            labeler_server.save_labels(
                Path(td),
                {
                    "clip": "data/raw/x.mp4",
                    "identities": {},
                    "frames": {"0": {"done": True, "boxes": []}} if has_frames else {},
                },
            )
            assert (Path(td) / "x.json").exists()
            assert (Path(td) / "x.mot.txt").exists() is has_frames
        assert "main.feedback #pInsights{display:none}" in (ROOT / "scripts/coach_page.html").read_text(
            encoding="utf-8"
        )

    def test_b61_build_lint_and_deploy_guards(self) -> None:
        installed = {d.metadata["Name"].lower() for d in importlib.metadata.distributions()}
        assert "opencv-python" not in installed
        assert "opencv-python-headless" in installed
        pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert "mot" in pyproj
        assert "wrap-descriptions = 0" in pyproj
        assert "opencv-python; sys_platform == 'never'" in pyproj
        deploy = (ROOT / "scripts/deploy_demo.sh").read_text(encoding="utf-8")
        assert '<html lang="en">' in deploy
        assert "origin/main" in deploy


class TestSecurityAndIdentityBugProperties:
    """Properties covering security scanners, PR oversight, and agent identity B62-B68."""

    @CFG_FAST
    @given(
        kind=st.sampled_from(["blanket", "sec"]),
        reason=st.sampled_from([None, "", "()", "ab", "valid reason"]),
        alias=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=6),
    )
    def test_b62_noqa_reason_torch_load_alias_and_pin_strictness(
        self, kind: str, reason: str | None, alias: str
    ) -> None:
        _check_noqa_and_pin(kind, reason, alias)

    @CFG_FAST
    @given(
        head_sha=st.text(alphabet="0123456789abcdef", min_size=8, max_size=8),
        states=st.lists(
            st.tuples(st.sampled_from(["APPROVED", "CHANGES_REQUESTED", "COMMENTED", "DISMISSED"]), st.booleans()),
            min_size=0,
            max_size=5,
        ),
    )
    def test_b63_approval_head_binding_and_fail_closed_pagination(
        self, head_sha: str, states: list[tuple[str, bool]]
    ) -> None:
        reviews = [
            {"user": {"login": "tk-o"}, "state": s, "commit_id": head_sha if on_head else "stale000"}
            for s, on_head in states
        ]
        decisive = [(s, on_head) for s, on_head in states if s in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}]
        assert check_pr_oversight.has_approver_approval(reviews, "tk-o", head_sha) is bool(
            decisive and decisive[-1] == ("APPROVED", True)
        )
        with (
            mock.patch(
                "scripts.check_pr_oversight._fetch_review_page",
                return_value=([{"id": 1}] * 100, '<https://api.github.com/next>; rel="next"'),
            ),
            pytest.raises(RuntimeError, match="review pages"),
        ):
            check_pr_oversight.fetch_pr_reviews("org/repo", 1, "tok", max_pages=1)

    @CFG_FAST
    @given(page_sizes=st.lists(st.integers(min_value=0, max_value=4), min_size=1, max_size=3))
    def test_b64_security_digest_pagination_and_rule_allowlists(self, page_sizes: list[int]) -> None:
        pages = [[{"number": f"{p}-{k}", "rule": {"id": "R"}} for k in range(sz)] for p, sz in enumerate(page_sizes)]
        proc = SimpleNamespace(returncode=0, stdout=json.dumps(pages), stderr="")
        with mock.patch("subprocess.run", return_value=proc):
            res = security_digest._fetch_alert_feed("o/r", "Dependabot", "dependabot/alerts")
        assert res.count == sum(page_sizes)
        assert len(res.highlights) == min(5, sum(page_sizes))
        toml_txt = "[allowlist]\npaths = ['a']\n[[rules]]\nid = 'r1'\n[rules.allowlist]\npaths = ['b']\n"
        assert len(security_digest.collect_gitleaks_allowlists(toml_txt)) == 2

    @CFG_FAST
    @given(bad_byte=st.integers(min_value=1, max_value=255))
    def test_b65_run_gitleaks_fails_closed_on_checksum_mismatch(self, bad_byte: int) -> None:
        resp = mock.MagicMock()
        resp.__enter__.return_value = resp
        resp.read.return_value = bytes([bad_byte]) * 64
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("scripts.run_gitleaks._platform_key", return_value=("darwin", "arm64")),
            mock.patch("urllib.request.urlopen", return_value=resp),
            pytest.raises(RuntimeError, match="SHA-256"),
        ):
            run_gitleaks._install_binary(Path(td) / "gitleaks")

    @CFG_FAST
    @given(xss=st.just("<script>\"'&</script>"), bad_slug=st.sampled_from(["bad/slug", "bad\r\n", "-lead"]))
    def test_b66_setup_github_app_escapes_html_and_checks_csrf_slug(self, xss: str, bad_slug: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            state = setup_github_app.ManifestSetupState(
                org="o", repo="r", name=xss, config_dir=Path(td), identity_file=Path(td) / "id.json", csrf_state="tok"
            )
            assert "<script>" not in setup_github_app.render_setup_page(state)
            with pytest.raises(ValueError, match="state"):
                setup_github_app.handle_manifest_callback(state, "state=wrong&code=abc123")
            with (
                mock.patch(
                    "scripts.setup_github_app.github_api_json", return_value={"id": "1", "pem": "PEM", "slug": bad_slug}
                ),
                pytest.raises(ValueError, match="slug"),
            ):
                setup_github_app.handle_manifest_callback(state, "state=tok&code=abc123")

    @CFG_FAST
    @given(
        spec=st.sampled_from([
            "--all",
            "--mirror",
            "origin main",
            "origin +feat:refs/heads/main",
            "origin refs/heads/*",
        ])
    )
    def test_b67_agent_git_blocks_all_main_push_forms(self, spec: str) -> None:
        assert agent_git.is_main_push(spec.split(), "feat/test") is True

    @CFG_FAST
    @given(text=st.text(alphabet="abcde \n", min_size=1, max_size=30))
    def test_b68_agent_gh_preserves_caller_file_and_idempotent_footer(self, text: str) -> None:
        once = agent_gh.append_agent_footer(text, "Bot")
        assert agent_gh.append_agent_footer(once, "Bot") == once
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src = d / "body.md"
            src.write_bytes(text.encode("utf-8"))
            args = ["pr", "create", "--body-file", str(src)]
            assert agent_gh._rewrite_body_flag(args, "Bot", include_footer=True, tmp_dir=d) != args
            assert src.read_bytes() == text.encode("utf-8")
            assert agent_gh._rewrite_body_flag(args, "Bot", include_footer=False, tmp_dir=d) == args
