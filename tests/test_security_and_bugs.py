import sys
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from code.reinforcementlearning import Environment, Agent
from code import pngtocsv, saveresults, scancontrols, segment_matrices, showresults, svgextractor, svgusagetool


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
    # Pre-populate goal state Q to verify terminal Bellman update ignores future Q
    agent.hatQ[0, 2, :] = 500.0
    agent.hatQ[1, 1, 4] = 10.0
    agent.learn(var_gamma=1.0, trainCycles=1)
    assert agent.hatQ[1, 1, 4] == pytest.approx(1000.0)


def test_show_without_background_image_does_not_crash_and_avoids_double_prefix(tmp_path):
    mat = np.full((4, 4), -1.0)
    mat[0, 0] = -99.0
    mat[0, 1] = 1000.0
    env = Environment(mat)
    agent = Agent(env, var_epsilon=0.5, distance_multiplier=1.03)
    agent.learn(var_gamma=1.0, trainCycles=50)
    agent.show("control_1", tmp_path, tmp_path, background_path=None, israndom="no")
    assert any(tmp_path.glob("control_1_*.png"))
    assert not any(tmp_path.glob("control_control_1_*.png"))


def test_saveresults_uses_1_indexed_segments_and_handles_none_matrix(tmp_path):
    # Agenttrainer writes path_control_1_optimal.npy for 2 controls (1 segment)
    np.save(tmp_path / "path_control_1_optimal.npy", np.array([[0, 0], [0, 1], [1, 1]]))
    saveresults.show_all_results(tmp_path, tmp_path, tmp_path / "missing.png", 2, "out.png", main_matrix=None)
    assert (tmp_path / "out.png").exists()


def test_showresults_headless_saves_and_closes_figures(tmp_path):
    plt.close("all")
    np.save(tmp_path / "path_control_1_optimal.npy", np.array([[0, 0], [0, 1], [1, 1]]))
    mat = np.full((4, 4), -1.0)
    showresults.show_all_results(tmp_path, tmp_path, tmp_path / "missing.png", 2, mat, 2, show=False)
    assert (tmp_path / "all_controls.png").exists()
    assert len(plt.get_fignums()) == 0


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


def test_svgextractor_preserves_nested_elements_without_mutating_source(tmp_path):
    nested_svg = tmp_path / "nested.svg"
    nested_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<g id="501_outer"><rect id="501_inner" width="10" height="10"/></g>'
        "</svg>",
        encoding="utf-8",
    )
    svgextractor.extract_svg_objects(nested_svg, tmp_path)
    outer_text = (tmp_path / "output_svgs" / "501_outer.svg").read_text(encoding="utf-8")
    inner_text = (tmp_path / "output_svgs" / "501_inner.svg").read_text(encoding="utf-8")
    assert "501_inner" in outer_text
    assert "<rect" in outer_text
    assert "<rect" in inner_text


def test_svgusagetool_loads_with_stdlib_tomllib_and_survives_bad_first_file(tmp_path):
    out_svgs = tmp_path / "output_svgs"
    out_svgs.mkdir()
    # First alphabetically: broken XML; second: DOCTYPE attack; third: valid SVG
    (out_svgs / "501.000_a_broken.svg").write_text("<svg><unclosed>", encoding="utf-8")
    (out_svgs / "501.000_b_doctype.svg").write_text(
        '<!DOCTYPE svg [<!ENTITY x "a">]><svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>',
        encoding="utf-8",
    )
    (out_svgs / "501.000_c_valid.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><rect width="5" height="5" fill="#fff"/></svg>',
        encoding="utf-8",
    )
    svgusagetool.combine_svgs(str(tmp_path), str(ROOT))
    combined = tmp_path / "combined_svgs" / "0_8.svg"
    assert combined.exists()
    assert "rect" in combined.read_text(encoding="utf-8")


def test_scancontrols_blocks_path_traversal_non_string_action_and_doctype(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    # Secret file outside output_svgs that traversal tries to read
    (tmp_path / "secret.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    (tmp_path / "filelist" / "controls.toml").write_text(
        '[files]\n"../secret.svg" = "start"\n"703.000_bad.svg" = 123\n',
        encoding="utf-8",
    )
    scancontrols.copy_svgs(str(tmp_path), str(tmp_path))
    assert not (tmp_path / "controls" / "start.svg").exists()

    # DOCTYPE in controls SVG must raise ValueError
    (tmp_path / "output_svgs" / "703.000_evil.svg").write_text(
        '<!DOCTYPE svg [<!ENTITY x "a">]><svg xmlns="http://www.w3.org/2000/svg"/>',
        encoding="utf-8",
    )
    (tmp_path / "filelist" / "controls.toml").write_text(
        '[files]\n"703.000_evil.svg" = "controls"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        scancontrols.copy_svgs(str(tmp_path), str(tmp_path))


def test_segment_matrices_preserves_float_precision_and_validates_bounds():
    int_matrix = np.array([[-1, -1, -20], [-1, -1, -1]], dtype=int)
    mats = segment_matrices.generate_segment_matrices(
        int_matrix, [(0, 0), (1, 2)], gradient=0.05, gradientStart=0.8
    )
    assert len(mats) == 1
    m = mats[0]
    assert m.dtype == float
    assert m[0, 0] == -99.0
    assert m[1, 2] == 1000.0
    assert m[0, 2] == -20.0
    # Cell (1, 1) is distance 1.0 from finish (1, 2): -1 * (0.8 + 1.0 * 0.05) = -0.85
    assert m[1, 1] == pytest.approx(-0.85)

    with pytest.raises(ValueError, match="ausserhalb"):
        segment_matrices.generate_segment_matrices(int_matrix, [(0, 0), (5, 5)])


def test_pngtocsv_overlays_layers_and_returns_matrix(tmp_path):
    png_dir = tmp_path / "pngs"
    png_dir.mkdir()
    # 2x2 image: pixel (0,0) black in 20.png (-20) and 0_8.png (-0.8); pixel (1,1) black only in 20.png
    img20 = Image.new("L", (2, 2), 255)
    img20.putpixel((0, 0), 0)
    img20.putpixel((1, 1), 0)
    img20.save(png_dir / "20.png")

    img08 = Image.new("L", (2, 2), 255)
    img08.putpixel((0, 0), 0)
    img08.save(png_dir / "0_8.png")

    csv_path = tmp_path / "out.csv"
    mat = pngtocsv.combine_pngs_to_csv(png_dir, csv_path, background=-1.0)
    assert mat is not None
    assert csv_path.exists()
    assert mat[0, 0] == pytest.approx(-0.8)  # higher layer overrides -20
    assert mat[1, 1] == pytest.approx(-20.0)
    assert mat[0, 1] == pytest.approx(-1.0)

