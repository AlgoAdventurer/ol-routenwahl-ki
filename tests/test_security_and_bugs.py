import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")

from code.reinforcementlearning import Environment, Agent
from code import saveresults, svgextractor, svgusagetool


def test_environment_missing_start_raises_value_error():
    mat = np.full((4, 4), -1.0)
    with pytest.raises(ValueError, match="Kein Startpunkt"):
        Environment(mat)


def test_diagonal_goal_reward_not_inflated():
    mat = np.full((3, 3), -1.0)
    mat[1, 1] = -99.0
    mat[0, 2] = 1000.0  # northeast diagonal from (1, 1)
    env = Environment(mat)
    agent = Agent(env, var_epsilon=0.0, distance_multiplier=1.03)
    # Force action 4 (northeast) manually via learn step
    agent.hatQ[1, 1, 4] = 10.0
    agent.learn(var_gamma=1.0, trainCycles=1)
    assert agent.hatQ[1, 1, 4] == pytest.approx(1000.0)


def test_show_without_background_image_does_not_crash(tmp_path):
    mat = np.full((4, 4), -1.0)
    mat[0, 0] = -99.0
    mat[0, 1] = 1000.0
    env = Environment(mat)
    agent = Agent(env, var_epsilon=0.5, distance_multiplier=1.03)
    agent.learn(var_gamma=1.0, trainCycles=50)
    agent.show("control_1", tmp_path, tmp_path, background_path=None, israndom="no")
    assert any(tmp_path.glob("control_control_1_*.png")) or any(tmp_path.glob("*.png"))


def test_saveresults_uses_1_indexed_segments_and_handles_none_matrix(tmp_path):
    # Agenttrainer writes path_control_1_optimal.npy for 2 controls (1 segment)
    np.save(tmp_path / "path_control_1_optimal.npy", np.array([[0, 0], [0, 1], [1, 1]]))
    saveresults.show_all_results(tmp_path, tmp_path, tmp_path / "missing.png", 2, "out.png", main_matrix=None)
    assert (tmp_path / "out.png").exists()


def test_svgextractor_rejects_doctype_and_sanitizes_ids(tmp_path):
    bad_svg = tmp_path / "bad.svg"
    bad_svg.write_text('<!DOCTYPE svg [<!ENTITY x "a">]><svg id="root"></svg>', encoding="utf-8")
    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        svgextractor.extract_svg_objects(bad_svg, tmp_path)

    good_svg = tmp_path / "good.svg"
    good_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><rect id="../../CON" width="10" height="10"/></svg>',
        encoding="utf-8",
    )
    svgextractor.extract_svg_objects(good_svg, tmp_path)
    out_files = list((tmp_path / "output_svgs").glob("*.svg"))
    assert len(out_files) == 1
    assert out_files[0].resolve().is_relative_to((tmp_path / "output_svgs").resolve())


def test_svgusagetool_loads_with_stdlib_tomllib(tmp_path):
    (tmp_path / "output_svgs").mkdir()
    (tmp_path / "output_svgs" / "501.000_road.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><rect width="5" height="5" fill="#fff"/></svg>',
        encoding="utf-8",
    )
    svgusagetool.combine_svgs(str(tmp_path), str(ROOT))
    assert (tmp_path / "combined_svgs" / "0_8.svg").exists()
