"""dataset_card 空 unknown 分支测试（真实数据某帧 unknown=0 的回归）。"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uof.cli.dataset as ds  # noqa: E402


def test_card_with_zero_unknown(tmp_path):
    """dist_bins=None（_range_stats 空分支）时 _write_card 不得抛错。"""
    out = tmp_path / "c"
    out.mkdir()
    stats = {
        "scene_id": "scene-x/abc",
        "grid": [200, 200, 16],
        "n_unknown_t0": 0,
        "n_go": 100,
        "n_held_out": 0,
        "unknown_frac": 0.0,
        "range_stats": {"dist_bins": None, "counts": []},
        "n_future_frames": 4,
        "future_unknown_counts": [0, 0, 0, 0],
        "history_frames": 4,
    }
    ds._write_card(out, {"meta": {"mode": "real", "held_out": "construction_vehicle",
                                  "n_frames": 1}, "n_scenes": 1, "scenes": [stats]})
    card = (out / "dataset_card.md").read_text(encoding="utf-8")
    assert "| scene-x/abc |" in card

    # 混合：一帧有 unknown 一帧无
    stats2 = dict(stats, n_unknown_t0=50, unknown_frac=0.001,
                  range_stats={"dist_bins": ["0-10"], "counts": [50]})
    out2 = tmp_path / "c2"
    out2.mkdir()
    ds._write_card(out2, {"meta": {"mode": "real", "held_out": "trailer", "n_frames": 2},
                          "n_scenes": 2, "scenes": [stats, stats2]})
    card2 = (out2 / "dataset_card.md").read_text(encoding="utf-8")
    assert "| 0-10 | 50 |" in card2