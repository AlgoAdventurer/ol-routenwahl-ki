import subprocess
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

import main as pipeline_main
from code.reinforcementlearning import Environment, Agent, train_agent
from code import agenttrainer, pngtocsv, saveresults, scancontrols, segment_matrices, showresults, startandfinish, svgconverter, svgextractor, svgusagetool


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
    agent.show("control_1", tmp_path, tmp_path, background_path=None, israndom="no", dpi=72)
    assert any(tmp_path.glob("control_1_*.png"))
    assert not any(tmp_path.glob("control_control_1_*.png"))


def test_saveresults_uses_1_indexed_segments_and_handles_none_matrix(tmp_path):
    # Agenttrainer writes path_control_1_optimal.npy for 2 controls (1 segment)
    np.save(tmp_path / "path_control_1_optimal.npy", np.array([[0, 0], [0, 1], [1, 1]]))
    saveresults.show_all_results(tmp_path, tmp_path, tmp_path / "missing.png", 2, "out.png", main_matrix=None, dpi=72)
    assert (tmp_path / "out.png").exists()


def test_showresults_headless_saves_and_closes_figures(tmp_path):
    plt.close("all")
    np.save(tmp_path / "path_control_1_optimal.npy", np.array([[0, 0], [0, 1], [1, 1]]))
    mat = np.full((4, 4), -1.0)
    showresults.show_all_results(tmp_path, tmp_path, tmp_path / "missing.png", 2, mat, 2, show=False, dpi=72)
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


def test_pngtocsv_composites_transparent_rgba_onto_white(tmp_path):
    png_dir = tmp_path / "pngs"
    png_dir.mkdir()
    # Inkscape-like transparent RGBA PNG: transparent black (0,0,0,0) must stay background, not turn black
    rgba = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
    rgba.putpixel((1, 0), (0, 0, 0, 255))
    rgba.save(png_dir / "20.png")

    csv_path = tmp_path / "nested" / "out.csv"
    mat = pngtocsv.combine_pngs_to_csv(png_dir, csv_path, background=-1.0)
    assert mat is not None
    assert csv_path.exists()
    assert mat[0, 1] == pytest.approx(-20.0)
    assert mat[0, 0] == pytest.approx(-1.0)
    assert mat[1, 0] == pytest.approx(-1.0)
    assert mat[1, 1] == pytest.approx(-1.0)


def test_agenttrainer_guards_and_single_segment_training(tmp_path):
    assert agenttrainer.train_all_agents([], 0.1, 1.0, [], tmp_path, tmp_path, None, 1.03, num_processes=4) == []

    mat = np.full((3, 3), -1.0)
    mat[0, 0] = -99.0
    mat[0, 1] = 1000.0

    with pytest.raises(ValueError, match="Zu wenige Trainingszyklen"):
        agenttrainer.train_all_agents([mat, mat], 0.1, 1.0, [10], tmp_path, tmp_path, None, 1.03)

    with pytest.raises(ValueError, match=">= 0"):
        agenttrainer.train_all_agents([mat], 0.1, 1.0, [-5], tmp_path, tmp_path, None, 1.03)

    np.random.seed(0)
    res = agenttrainer.train_all_agents(
        [mat], 0.5, 1.0, [150], tmp_path / "temp", tmp_path / "out", None, 1.03, num_processes=8, plot_dpi=72
    )
    assert res == [{"idx": 0, "control": "control_1"}]
    assert (tmp_path / "temp" / "control_1.npy").exists()
    assert any((tmp_path / "out").glob("control_1_*.png"))


def test_train_agent_sanitizes_control_number_and_blocks_traversal(tmp_path):
    mat = np.full((3, 3), -1.0)
    mat[0, 0] = -99.0
    mat[0, 1] = 1000.0
    temp_dir = tmp_path / "temp"
    out_dir = tmp_path / "out"

    np.random.seed(1)
    train_agent(mat, 0.5, 1.0, 150, temp_dir, out_dir, None, "../../escape", 1.03, plot_dpi=72)
    assert (temp_dir / "escape.npy").exists()
    assert not (tmp_path / "escape.npy").exists()

    # Numeric control_number must also work without TypeError
    train_agent(mat, 0.5, 1.0, 150, temp_dir, out_dir, None, 7, 1.03, plot_dpi=72)
    assert (temp_dir / "7.npy").exists()

    with pytest.raises(ValueError, match="Ungültiger Kontrollpunkt-Name"):
        train_agent(mat, 0.2, 1.0, 5, temp_dir, out_dir, None, "..", 1.03)


def test_svgconverter_validates_dpi_passes_timeout_and_propagates_failures(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="DPI"):
        svgconverter._convert_single_svg(tmp_path / "a.svg", tmp_path / "a.png", "inkscape", dpi=0)
    with pytest.raises(ValueError, match="DPI"):
        svgconverter._convert_single_svg(tmp_path / "a.svg", tmp_path / "a.png", "inkscape", dpi=True)
    with pytest.raises(ValueError, match="Timeout"):
        svgconverter.convert_all_svgs(tmp_path, dpi=60, timeout=True)
    assert svgconverter._convert_single_svg(tmp_path / "missing.svg", tmp_path / "a.png", "inkscape", dpi=60) is False

    calls = []

    def fake_run(cmd, check=False, timeout=None):
        calls.append((cmd, check, timeout))
        if "timeout.svg" in cmd[1]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
        if "fail.svg" in cmd[1]:
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd)
        if "silent_empty.svg" not in cmd[1]:
            export_arg = next(a for a in cmd if str(a).startswith("--export-filename="))
            out_png = Path(str(export_arg).removeprefix("--export-filename="))
            Image.new("RGB", (2, 2), (255, 255, 255)).save(out_png)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(svgconverter.subprocess, "run", fake_run)
    monkeypatch.setattr(svgconverter, "find_inkscape_executable", lambda: "inkscape")

    combined = tmp_path / "combined_svgs"
    combined.mkdir()
    assert svgconverter.convert_all_svgs(tmp_path, dpi=60, num_processes=1) == []

    (combined / "ok.svg").write_text("<svg/>", encoding="utf-8")
    out = svgconverter.convert_all_svgs(tmp_path, dpi=60, num_processes=4, timeout=45)
    assert len(out) == 1
    assert out[0].is_file()
    assert calls[-1][2] == 45
    assert Path(calls[-1][0][1]).is_absolute()

    (combined / "timeout.svg").write_text("<svg/>", encoding="utf-8")
    (combined / "fail.svg").write_text("<svg/>", encoding="utf-8")
    (combined / "silent_empty.svg").write_text("<svg/>", encoding="utf-8")
    with pytest.raises(RuntimeError, match="3 von 4"):
        svgconverter.convert_all_svgs(tmp_path, dpi=60, num_processes=1, timeout=10)


def test_svgusagetool_parses_css_style_whitespace_and_ignores_non_numeric_toml(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "filelist" / "filelist.toml").write_text(
        '[files]\n"505.000" = -1.5\n"506.000" = true\n"507.000" = "bad"\n',
        encoding="utf-8",
    )
    out_svgs = tmp_path / "output_svgs"
    out_svgs.mkdir()
    (out_svgs / "505.000_paths.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<path id="line_only" style="fill: none; stroke: #222" d="M0 0 L10 10"/>'
        '<path id="filled_only" style="fill: #ff0000; stroke: none" d="M0 0 L10 0 L10 10 Z"/>'
        "</svg>",
        encoding="utf-8",
    )
    svgusagetool.combine_svgs(str(tmp_path), str(tmp_path))
    combined_xml = (tmp_path / "combined_svgs" / "1_5.svg").read_text(encoding="utf-8")
    assert 'id="line_only"' in combined_xml
    assert 'id="filled_only"' in combined_xml
    # Verify line_only kept fill="none" and filled_only kept fill="black"
    import xml.etree.ElementTree as ET
    root = ET.fromstring(combined_xml)
    by_id = {el.get("id"): el for el in root.iter() if el.get("id")}
    assert by_id["line_only"].get("fill") == "none"
    assert by_id["line_only"].get("stroke") == "black"
    assert by_id["filled_only"].get("fill") == "black"
    assert not (tmp_path / "combined_svgs" / "True.svg").exists()


def test_saveresults_and_showresults_edge_cases(tmp_path):
    out_dir = tmp_path / "sub_out"
    # Empty path (no npy files) should not fail; traversal filename stays inside out_dir
    saveresults.show_all_results(tmp_path, out_dir, tmp_path / "missing.png", 2, "../escaped.png", main_matrix=None, dpi=72)
    assert (out_dir / "escaped.png").exists()
    assert not (tmp_path / "escaped.png").exists()

    with pytest.raises(ValueError, match="Ausgabedateiname"):
        saveresults.show_all_results(tmp_path, out_dir, tmp_path / "missing.png", 2, "..", main_matrix=None)

    with pytest.raises(ValueError, match="scale_factor"):
        showresults.show_all_results(tmp_path, out_dir, tmp_path / "missing.png", 2, None, 0, show=False)

    # Malformed 1D path array must be skipped safely
    np.save(tmp_path / "path_control_1_optimal.npy", np.array([1, 2, 3]))
    showresults.show_all_results(tmp_path, out_dir, tmp_path / "missing.png", 2, None, 2, show=False, dpi=72)
    assert (out_dir / "all_controls.png").exists()


def test_scancontrols_reads_tspan_numbers_and_nested_style_stroke_groups(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    (tmp_path / "filelist" / "controls.toml").write_text(
        '[files]\n'
        '"704.000_numbers.svg" = "numbers"\n'
        '"703.000_controls.svg" = "controls"\n'
        '"701.000_start.svg" = "start"\n',
        encoding="utf-8",
    )
    # Inkscape-style <text><tspan> numbers placed at (90, 10) for #1 and (10, 10) for #2
    (tmp_path / "output_svgs" / "704.000_numbers.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<text><tspan x="90" y="10">1</tspan></text>'
        '<text x="10" y="10"><tspan>2</tspan></text>'
        "</svg>",
        encoding="utf-8",
    )
    # Nested <g> with inline style="stroke:#a020f0" and reversed geometric order
    (tmp_path / "output_svgs" / "703.000_controls.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        "<g><g id=\"layer\"><g style=\"fill:none; stroke: #a020f0\">"
        '<g id="left_ctrl"><circle cx="10" cy="10" r="4"/></g>'
        '<g id="right_ctrl"><path d="M 88 8 L 92 12"/></g>'
        "</g></g></g></svg>",
        encoding="utf-8",
    )
    (tmp_path / "output_svgs" / "701.000_start.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><polygon points="0,0 4,4 0,4"/></svg>',
        encoding="utf-8",
    )

    count = scancontrols.count_controls(str(tmp_path), str(tmp_path))
    assert count == 3  # start.svg + control1.svg + control2.svg
    ctrl1 = (tmp_path / "controls" / "control1.svg").read_text(encoding="utf-8")
    ctrl2 = (tmp_path / "controls" / "control2.svg").read_text(encoding="utf-8")
    # Control #1 is near (90, 10) -> right_ctrl; Control #2 is near (10, 10) -> left_ctrl
    assert "right_ctrl" in ctrl1
    assert "left_ctrl" in ctrl2


def test_svgusagetool_only_normalizes_renderable_shapes_and_preserves_hidden_elements(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "filelist" / "filelist.toml").write_text(
        '[files]\n"505.000" = -1.2\n',
        encoding="utf-8",
    )
    out_svgs = tmp_path / "output_svgs"
    out_svgs.mkdir()
    (out_svgs / "505.000_layer.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<defs><clipPath id="clip1"><rect id="clip_rect" width="10" height="10"/></clipPath></defs>'
        '<g id="stroke_grp" fill="none" stroke="#111">'
        '<path id="road" d="M 0 0 L 10 0"/>'
        '<path id="ghost" style="fill: none; stroke: none" d="M 0 5 L 10 5"/>'
        "</g></svg>",
        encoding="utf-8",
    )

    svgusagetool.combine_svgs(str(tmp_path), str(tmp_path))
    import xml.etree.ElementTree as ET
    root = ET.fromstring((tmp_path / "combined_svgs" / "1_2.svg").read_text(encoding="utf-8"))
    by_id = {el.get("id"): el for el in root.iter() if el.get("id")}

    # Container tags <svg> and <g> must NOT get fill="black"
    assert root.get("fill") is None
    assert by_id["stroke_grp"].get("fill") is None
    # <defs>/<clipPath> shapes must remain untouched
    assert by_id["clip_rect"].get("fill") is None
    # Stroke path stays stroke-only, hidden path stays hidden
    assert by_id["road"].get("fill") == "none"
    assert by_id["road"].get("stroke") == "black"
    assert by_id["ghost"].get("fill") == "none"
    assert by_id["ghost"].get("stroke") == "none"


def test_full_pipeline_end_to_end(tmp_path, monkeypatch):
    """End-to-end integration test across all pipeline stages without requiring Inkscape/Tk."""
    project_dir = tmp_path / "project"
    temp_dir = tmp_path / "temp"
    out_dir = tmp_path / "out"
    (project_dir / "filelist").mkdir(parents=True)
    temp_dir.mkdir()
    out_dir.mkdir()

    # Minimal TOML mappings for terrain layers and controls
    (project_dir / "filelist" / "filelist.toml").write_text(
        '[files]\n"501.000_road" = -0.8\n"201.000_wall" = -20.0\n',
        encoding="utf-8",
    )
    (project_dir / "filelist" / "controls.toml").write_text(
        '[files]\n"701.000_start" = "start"\n"706.000_finish" = "finish"\n"703.000_controls" = "controls"\n',
        encoding="utf-8",
    )

    # Synthetic map SVG with road layer, impassable wall layer, start, finish and one control
    map_svg = tmp_path / "map.svg"
    map_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="5" height="5">'
        '<g id="501.000_road"><line x1="0" y1="0" x2="4" y2="0" stroke="#000"/></g>'
        '<g id="201.000_wall"><rect x="2" y="1" width="1" height="3" fill="#000"/></g>'
        '<g id="701.000_start"><polygon points="0,0 1,1 0,1"/></g>'
        '<g id="706.000_finish"><circle cx="4" cy="4" r="1"/></g>'
        '<g id="703.000_controls"><g stroke="#a020f0"><g><circle cx="2" cy="0" r="1"/></g></g></g>'
        "</svg>",
        encoding="utf-8",
    )

    # 1. Extract objects -> output_svgs/
    svgextractor.extract_svg_objects(map_svg, temp_dir)
    assert (temp_dir / "output_svgs" / "501.000_road.svg").exists()
    assert (temp_dir / "output_svgs" / "201.000_wall.svg").exists()

    # 2. Combine layers -> combined_svgs/
    svgusagetool.combine_svgs(str(temp_dir), str(project_dir))
    assert (temp_dir / "combined_svgs" / "0_8.svg").exists()
    assert (temp_dir / "combined_svgs" / "20_0.svg").exists()

    # 3. Scan controls -> controls/
    controls_count = scancontrols.count_controls(str(temp_dir), str(project_dir))
    assert controls_count == 3  # start + finish + control1

    # 4. Convert combined SVGs to transparent RGBA PNGs (mocking Inkscape rasterization)
    def fake_inkscape(cmd, check=False, timeout=None):
        in_svg = Path(cmd[1])
        export_arg = next(a for a in cmd if str(a).startswith("--export-filename="))
        out_png = Path(str(export_arg).removeprefix("--export-filename="))
        img = Image.new("RGBA", (5, 5), (0, 0, 0, 0))
        if in_svg.stem == "0_8":
            # Fast road along top row y=0
            for x in range(5):
                img.putpixel((x, 0), (0, 0, 0, 255))
        elif in_svg.stem == "20_0":
            # Expensive wall blocking direct center column x=2, rows y=1..3
            for y in range(1, 4):
                img.putpixel((2, y), (0, 0, 0, 255))
        img.save(out_png)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(svgconverter.subprocess, "run", fake_inkscape)
    monkeypatch.setattr(svgconverter, "find_inkscape_executable", lambda: "inkscape")
    pngs = svgconverter.convert_all_svgs(temp_dir, dpi=60, num_processes=1)
    assert len(pngs) == 2

    # 5. Rasterize PNG layers to cost matrix + CSV
    main_csv = temp_dir / "main_map.csv"
    main_matrix = pngtocsv.combine_pngs_to_csv(temp_dir / "output_pngs", main_csv)
    assert main_matrix is not None
    assert main_matrix.shape == (5, 5)
    assert main_matrix[0, 2] == pytest.approx(-0.8)   # fast road
    assert main_matrix[2, 2] == pytest.approx(-20.0)  # obstacle wall

    # 6. Build segment matrices for Start (2,0) -> Control (0,4) -> Finish (4,4)
    controls = [(2, 0), (0, 4), (4, 4)]
    matrices = segment_matrices.generate_segment_matrices(main_matrix, controls, gradient=0.05, gradientStart=0.8)
    distances = segment_matrices.calculate_distances(controls)
    assert len(matrices) == 2
    assert len(distances) == 2

    # 7. Train RL agents for all segments
    np.random.seed(42)
    cycles = [max(400, int(100 * d)) for d in distances]
    results_list = agenttrainer.train_all_agents(
        matrices, 0.25, 0.95, cycles, temp_dir, out_dir, None, 1.03, num_processes=1, plot_dpi=72
    )
    assert len(results_list) == 2
    assert (temp_dir / "path_control_1_optimal.npy").exists()
    assert (temp_dir / "path_control_2_optimal.npy").exists()

    # 8. Aggregate visualization outputs (showresults headless + saveresults)
    main_png = temp_dir / "main_image.png"
    Image.new("RGB", (10, 10), (255, 255, 255)).save(main_png)
    plt.close("all")
    showresults.show_all_results(temp_dir, out_dir, main_png, len(controls), main_matrix, scale_factor=2, show=False, dpi=72)
    saveresults.show_all_results(temp_dir, out_dir, main_png, len(controls), "combined_routes.png", main_matrix=main_matrix, dpi=72)

    assert (out_dir / "all_controls.png").exists()
    assert (out_dir / "combined_routes.png").exists()
    assert len(plt.get_fignums()) == 0


def test_agent_show_detects_deterministic_cycle_and_validates_inputs(tmp_path):
    plt.close("all")
    with pytest.raises(ValueError, match="2D"):
        Environment(np.array([-99.0, 1000.0]))

    mat = np.full((3, 3), -1.0)
    mat[0, 0] = -99.0
    mat[2, 2] = 1000.0
    env = Environment(mat)

    with pytest.raises(ValueError, match="Ungültige Aktion"):
        env.move(8, 0, 0)

    agent = Agent(env, var_epsilon=0.2, distance_multiplier=1.03)
    with pytest.raises(ValueError, match="trainCycles"):
        agent.learn(0.9, -1)
    with pytest.raises(ValueError, match="max_steps"):
        agent.show("control_x", tmp_path, tmp_path, israndom="no", max_steps=0)

    # Create deterministic 2-state cycle: (0,0) -> East (1) -> (0,1) -> West (3) -> (0,0)
    agent.hatQ[:, :, :] = -5.0
    agent.hatQ[0, 0, 1] = 10.0
    agent.hatQ[0, 1, 3] = 10.0

    agent.show("control_cycle", tmp_path, tmp_path, israndom="no", dpi=72)
    failed_npy = tmp_path / "path_control_cycle_failed.npy"
    assert failed_npy.exists()
    assert (tmp_path / "control_cycle_failed.png").exists()
    saved_path = np.load(failed_npy)
    assert saved_path.tolist() == [[0, 0], [0, 1], [0, 0]]
    assert len(plt.get_fignums()) == 0

    # Wall collision loop: (0,0) -> North (0) -> stays at (0,0) -> stops after 1 step
    agent.hatQ[0, 0, :] = -5.0
    agent.hatQ[0, 0, 0] = 10.0
    agent.show("control_wall", tmp_path, tmp_path, israndom="no", dpi=72)
    wall_path = np.load(tmp_path / "path_control_wall_failed.npy")
    assert wall_path.tolist() == [[0, 0], [0, 0]]
    assert len(plt.get_fignums()) == 0


def test_segment_matrices_rejects_identical_controls_and_non_2d():
    with pytest.raises(ValueError, match="2D"):
        segment_matrices.generate_segment_matrices(np.array([-1.0, -1.0]), [(0, 0), (0, 1)])

    mat = np.full((3, 3), -1.0)
    with pytest.raises(ValueError, match="identisch"):
        segment_matrices.generate_segment_matrices(mat, [(1, 1), (1, 1)])


def test_startandfinish_clamping_double_click_guard_and_controls(tmp_path, monkeypatch):
    plt.close("all")
    png_path = tmp_path / "map.png"
    Image.new("RGB", (10, 8), (200, 200, 200)).save(png_path)
    mat = np.full((4, 5), -1.0)

    with pytest.raises(ValueError, match="2D"):
        startandfinish.select_point(png_path, np.array([1.0, 2.0]))

    monkeypatch.setattr(startandfinish.plt, "pause", lambda _s: None)

    class FakeEvent:
        def __init__(self, canvas, inaxes, xdata, ydata):
            self.name = "button_press_event"
            self.canvas = canvas
            self.inaxes = inaxes
            self.xdata = xdata
            self.ydata = ydata
            self.button = 1
            self.x = 0
            self.y = 0
            self.key = None
            self.guiEvent = None

    # Test out-of-bounds clamping + double-click guard
    def show_clamped_double_click():
        fig = plt.gcf()
        ax = fig.axes[0]
        fig.canvas.callbacks.process("button_press_event", FakeEvent(fig.canvas, ax, -12.0, 99.0))
        # Second click must be ignored because done['value'] is already True
        fig.canvas.callbacks.process("button_press_event", FakeEvent(fig.canvas, ax, 2.0, 2.0))

    monkeypatch.setattr(startandfinish.plt, "show", show_clamped_double_click)
    assert startandfinish.select_point(png_path, mat, label="Start") == (3, 0)
    assert len(plt.get_fignums()) == 0

    # Test rounding to nearest pixel center (xdata=1.8 -> col 2, ydata=2.2 -> row 2)
    def show_center_click():
        fig = plt.gcf()
        ax = fig.axes[0]
        fig.canvas.callbacks.process("button_press_event", FakeEvent(fig.canvas, ax, 1.8, 2.2))

    monkeypatch.setattr(startandfinish.plt, "show", show_center_click)
    assert startandfinish.select_point(png_path, mat, label="Punkt") == (2, 2)
    assert len(plt.get_fignums()) == 0

    # Test cancel / no click returns None
    monkeypatch.setattr(startandfinish.plt, "show", lambda: None)
    assert startandfinish.select_point(png_path, mat, label="Abbruch") is None
    assert len(plt.get_fignums()) == 0

    # Test select_controls and select_controls_freeform sequencing
    picks = iter([(0, 0), (1, 2), None])
    monkeypatch.setattr(startandfinish, "select_point", lambda *_a, **_kw: next(picks))
    assert startandfinish.select_controls(4, mat, png_path) == [(0, 0), (1, 2)]

    free_picks = iter([(0, 1), (3, 4), None])
    monkeypatch.setattr(startandfinish, "select_point", lambda *_a, **_kw: next(free_picks))
    assert startandfinish.select_controls_freeform(mat, png_path) == [(0, 1), (3, 4)]


def test_saveresults_and_showresults_handle_corrupt_npy_without_figure_leaks(tmp_path):
    plt.close("all")
    out_dir = tmp_path / "out"
    (tmp_path / "path_control_1_optimal.npy").write_bytes(b"not-a-valid-npy")

    with pytest.raises(ValueError, match="Ausgabedateiname"):
        saveresults.show_all_results(tmp_path, out_dir, tmp_path / "missing.png", 2, "..", main_matrix=None)
    assert len(plt.get_fignums()) == 0

    saveresults.show_all_results(tmp_path, out_dir, tmp_path / "missing.png", 2, "safe.png", main_matrix=None, dpi=72)
    assert (out_dir / "safe.png").exists()
    assert len(plt.get_fignums()) == 0

    showresults.show_all_results(tmp_path, out_dir, tmp_path / "missing.png", 2, None, 2, show=False, dpi=72)
    assert (out_dir / "all_controls.png").exists()
    assert len(plt.get_fignums()) == 0


def test_dpi_and_matrix_dim_guards(tmp_path):
    mat = np.full((3, 3), -1.0)
    mat[0, 0] = -99.0
    mat[0, 1] = 1000.0
    agent = Agent(Environment(mat), var_epsilon=0.0, distance_multiplier=1.03)

    with pytest.raises(ValueError, match="dpi"):
        agent.show("control_1", tmp_path, tmp_path, israndom="no", dpi=0)
    with pytest.raises(ValueError, match="plot_dpi"):
        train_agent(mat, 0.1, 1.0, 1, tmp_path, tmp_path, None, "control_1", 1.03, plot_dpi=0)
    with pytest.raises(ValueError, match="plot_dpi"):
        agenttrainer.train_all_agents([mat], 0.1, 1.0, [1], tmp_path, tmp_path, None, 1.03, num_processes=1, plot_dpi=0)
    with pytest.raises(ValueError, match="dpi"):
        showresults.show_all_results(tmp_path, tmp_path, tmp_path / "missing.png", 2, None, 2, show=False, dpi=0)
    with pytest.raises(ValueError, match="2D"):
        showresults.show_all_results(tmp_path, tmp_path, tmp_path / "missing.png", 2, np.array([1.0, 2.0]), 2, show=False)
    with pytest.raises(ValueError, match="dpi"):
        saveresults.show_all_results(tmp_path, tmp_path, tmp_path / "missing.png", 2, "out.png", dpi=0)
    with pytest.raises(ValueError, match="2D"):
        saveresults.show_all_results(tmp_path, tmp_path, tmp_path / "missing.png", 2, "out.png", main_matrix=np.array([1.0]))


def test_main_run_pipeline_headless_and_guards(tmp_path, monkeypatch):
    project_dir = tmp_path / "proj"
    out_dir = tmp_path / "out"
    (project_dir / "filelist").mkdir(parents=True)
    (project_dir / "filelist" / "filelist.toml").write_text('[files]\n"501.000_road" = -0.8\n', encoding="utf-8")
    (project_dir / "filelist" / "controls.toml").write_text('[files]\n"701.000_start" = "start"\n', encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        pipeline_main.run_pipeline(tmp_path / "nonexistent.svg", out_dir, project_dir=project_dir)
    with pytest.raises(ValueError, match="dpi"):
        pipeline_main.run_pipeline(tmp_path / "nonexistent.svg", out_dir, dpi=0)
    with pytest.raises(ValueError, match="scale_factor"):
        pipeline_main.run_pipeline(tmp_path / "nonexistent.svg", out_dir, scale_factor=0)

    map_svg = tmp_path / "map.svg"
    map_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4">'
        '<g id="501.000_road"><rect x="0" y="0" width="4" height="1" fill="#000"/></g>'
        '<g id="701.000_start"><polygon points="0,0 1,1 0,1"/></g>'
        "</svg>",
        encoding="utf-8",
    )

    def fake_inkscape(cmd, check=False, timeout=None):
        export_arg = next(a for a in cmd if str(a).startswith("--export-filename="))
        out_png = Path(str(export_arg).removeprefix("--export-filename="))
        out_png.parent.mkdir(parents=True, exist_ok=True)
        size = (8, 8) if out_png.name == "main_image.png" else (4, 4)
        img = Image.new("RGBA", size, (0, 0, 0, 0))
        img.putpixel((0, 0), (0, 0, 0, 255))
        img.save(out_png)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(svgconverter.subprocess, "run", fake_inkscape)
    monkeypatch.setattr(svgconverter, "find_inkscape_executable", lambda: "inkscape")

    # Cancelled when fewer than 2 controls are selected
    cancelled = pipeline_main.run_pipeline(
        map_svg,
        out_dir / "cancel",
        project_dir=project_dir,
        dpi=60,
        scale_factor=2,
        trainCycles=50,
        num_processes=1,
        control_coords=[(0, 0)],
        show_results_gui=False,
        plot_dpi=72,
    )
    assert cancelled["status"] == "cancelled"

    # Full run via main.run_pipeline
    np.random.seed(7)
    res = pipeline_main.run_pipeline(
        map_svg,
        out_dir / "full",
        project_dir=project_dir,
        dpi=60,
        scale_factor=2,
        trainCycles=200,
        num_processes=1,
        control_coords=[(0, 0), (0, 3)],
        show_results_gui=False,
        plot_dpi=72,
    )
    assert res["status"] == "ok"
    assert res["controls_count"] == 1
    assert (out_dir / "full" / "all_controls.png").exists()
    assert (out_dir / "full" / "temp" / "main_map.csv").exists()
    assert len(plt.get_fignums()) == 0


def test_svgextractor_disambiguates_sanitized_collisions_and_skips_blank_ids(tmp_path):
    svg = tmp_path / "collisions.svg"
    svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<rect id="   " width="1" height="1"/>'
        '<rect id="layer:1" width="1" height="1"/>'
        '<rect id="layer/1" width="2" height="2"/>'
        '<rect id="Wald" width="3" height="3"/>'
        '<rect id="wald" width="4" height="4"/>'
        "</svg>",
        encoding="utf-8",
    )
    svgextractor.extract_svg_objects(svg, tmp_path)
    out_files = sorted(p.name for p in (tmp_path / "output_svgs").glob("*.svg"))
    assert len(out_files) == 4
    assert "layer_1.svg" in out_files
    assert "layer_1_2.svg" in out_files
    assert "Wald.svg" in out_files
    assert "wald_2.svg" in out_files


def test_pngtocsv_deterministic_tiebreak_skips_dirs_and_validates_background(tmp_path):
    png_dir = tmp_path / "pngs"
    png_dir.mkdir()
    # Directory ending in .png must be skipped safely
    (png_dir / "5.png").mkdir()

    # Two files with identical numeric value (-1.0) and different dimensions:
    # alphabetical tie-break guarantees "1.png" (2x2) is sampled first before "1_0.png" (4x4).
    img_a = Image.new("LA", (2, 2), (0, 0))  # transparent LA -> must composite to white
    img_a.putpixel((0, 0), (0, 255))
    img_a.save(png_dir / "1.png")

    img_b = Image.new("L", (4, 4), 255)
    img_b.putpixel((3, 3), 0)
    img_b.save(png_dir / "1_0.png")

    with pytest.raises(ValueError, match="background"):
        pngtocsv.combine_pngs_to_csv(png_dir, tmp_path / "bad.csv", background=float("nan"))

    mat = pngtocsv.combine_pngs_to_csv(png_dir, tmp_path / "ok.csv", background=-1.5)
    assert mat is not None
    assert mat.shape == (2, 2)
    assert mat[0, 0] == pytest.approx(-1.0)
    assert mat[1, 1] == pytest.approx(-1.0)
    assert mat[0, 1] == pytest.approx(-1.5)


def test_svgusagetool_rejects_nan_inf_non_dict_and_preserves_defs_groups_and_hidden_lines(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()

    # Non-dict [files] must raise KeyError
    (tmp_path / "filelist" / "filelist.toml").write_text('files = "invalid"\n', encoding="utf-8")
    with pytest.raises(KeyError, match=r"\[files\]"):
        svgusagetool.combine_svgs(str(tmp_path), str(tmp_path))

    # NaN / Inf values must be ignored; <defs><g> and <line stroke="none"> must stay untouched/hidden
    (tmp_path / "filelist" / "filelist.toml").write_text(
        '[files]\n"505.000" = -1.2\n"506.000" = nan\n"507.000" = inf\n',
        encoding="utf-8",
    )
    (tmp_path / "output_svgs" / "505.000_shapes.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<defs><g id="def_grp" fill="#ff0000"><rect id="def_rect" width="5" height="5"/></g></defs>'
        '<line id="hidden_line" x1="0" y1="0" x2="5" y2="5" stroke="none"/>'
        '<line id="visible_line" x1="0" y1="1" x2="5" y2="1" stroke="#333"/>'
        "</svg>",
        encoding="utf-8",
    )
    (tmp_path / "output_svgs" / "506.000_nan.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    (tmp_path / "output_svgs" / "507.000_inf.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")

    svgusagetool.combine_svgs(str(tmp_path), str(tmp_path))
    assert not (tmp_path / "combined_svgs" / "nan.svg").exists()
    assert not (tmp_path / "combined_svgs" / "inf.svg").exists()

    import xml.etree.ElementTree as ET
    root = ET.fromstring((tmp_path / "combined_svgs" / "1_2.svg").read_text(encoding="utf-8"))
    by_id = {el.get("id"): el for el in root.iter() if el.get("id")}
    assert by_id["def_grp"].get("fill") == "#ff0000"
    assert by_id["def_rect"].get("fill") is None
    assert by_id["hidden_line"].get("stroke") == "none"
    assert by_id["hidden_line"].get("fill") == "none"
    assert by_id["visible_line"].get("stroke") == "black"
    assert by_id["visible_line"].get("fill") == "none"


def test_scancontrols_text_coords_units_and_rl_finite_bool_guards():
    import xml.etree.ElementTree as ET
    te = ET.fromstring('<text x="  " y="12.5px"><tspan x="90px">1</tspan></text>')
    assert scancontrols._text_coords(te) == (90.0, 12.5)

    bad_mat = np.array([[-99.0, float("nan")], [-1.0, 1000.0]])
    with pytest.raises(ValueError, match="NaN oder Inf"):
        Environment(bad_mat)

    ok_mat = np.array([[-99.0, -1.0], [-1.0, 1000.0]])
    env = Environment(ok_mat)
    with pytest.raises(ValueError, match="distance_multiplier"):
        Agent(env, var_epsilon=0.1, distance_multiplier=0.0)
    with pytest.raises(ValueError, match="var_epsilon"):
        Agent(env, var_epsilon=True, distance_multiplier=1.03)
    agent = Agent(env, var_epsilon=0.1, distance_multiplier=1.03)
    with pytest.raises(ValueError, match="trainCycles"):
        agent.learn(0.9, True)
    with pytest.raises(ValueError, match="var_gamma"):
        agent.learn(float("inf"), 5)


def test_pipeline_and_results_reject_bool_and_nonfinite_params(tmp_path):
    import main as pipeline_main
    from code import saveresults, showresults

    dummy_svg = tmp_path / "map.svg"
    dummy_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")

    for bad_kwargs in (
        {"dpi": True},
        {"dpi": float("nan")},
        {"scale_factor": True},
        {"scale_factor": float("inf")},
        {"trainCycles": True},
        {"trainCycles": -10},
        {"plot_dpi": True},
        {"plot_dpi": float("nan")},
        {"var_epsilon": True},
        {"var_epsilon": 1.5},
        {"var_gamma": True},
        {"var_gamma": -0.1},
        {"distance_multiplier": True},
        {"distance_multiplier": 0.0},
    ):
        with pytest.raises(ValueError):
            pipeline_main.run_pipeline(dummy_svg, tmp_path / "out", **bad_kwargs)

    mat = np.array([[-1.0, -1.0], [-1.0, -1.0]])
    with pytest.raises(ValueError, match="plot_dpi"):
        agenttrainer.train_all_agents([mat], 0.1, 0.9, [5], tmp_path, tmp_path, tmp_path / "m.png", 1.03, plot_dpi=True)
    with pytest.raises(ValueError, match="plot_dpi"):
        agenttrainer.train_all_agents([mat], 0.1, 0.9, [5], tmp_path, tmp_path, tmp_path / "m.png", 1.03, plot_dpi=float("nan"))
    with pytest.raises(ValueError, match="Trainingszyklen"):
        agenttrainer.train_all_agents([mat], 0.1, 0.9, [True], tmp_path, tmp_path, tmp_path / "m.png", 1.03)
    with pytest.raises(ValueError, match="Trainingszyklen"):
        agenttrainer.train_all_agents([mat], 0.1, 0.9, [float("nan")], tmp_path, tmp_path, tmp_path / "m.png", 1.03)
    with pytest.raises(ValueError, match="num_processes"):
        agenttrainer.train_all_agents([mat], 0.1, 0.9, [5], tmp_path, tmp_path, tmp_path / "m.png", 1.03, num_processes=True)
    with pytest.raises(ValueError, match="gradient"):
        segment_matrices.generate_segment_matrices(mat, [(0, 0), (1, 1)], gradient=True)
    with pytest.raises(ValueError, match="gradientStart"):
        segment_matrices.generate_segment_matrices(mat, [(0, 0), (1, 1)], gradientStart=float("nan"))
    with pytest.raises(ValueError, match="NaN"):
        segment_matrices.generate_segment_matrices(np.array([[float("nan"), -1.0], [-1.0, -1.0]]), [(0, 0), (1, 1)])
    with pytest.raises(ValueError, match="Koordinate"):
        segment_matrices.generate_segment_matrices(mat, [(True, 0), (1, 1)])

    with pytest.raises(ValueError, match="scale_factor"):
        showresults.show_all_results(tmp_path, tmp_path / "out", tmp_path / "m.png", 2, mat, True, show=False)
    with pytest.raises(ValueError, match="dpi"):
        showresults.show_all_results(tmp_path, tmp_path / "out", tmp_path / "m.png", 2, mat, 1, show=False, dpi=True)
    with pytest.raises(ValueError, match="dpi"):
        saveresults.show_all_results(tmp_path, tmp_path / "out", tmp_path / "m.png", 2, "out.png", mat, dpi=float("nan"))


def test_fast_learn_matches_generic_semantics_and_rejects_bad_params(tmp_path):
    mat = np.array([
        [-99.0, -1.0, -20.0],
        [-1.0, -2.0, -1.0],
        [-20.0, -1.0, 1000.0],
    ], dtype=float)

    class SubEnv(Environment):
        pass

    # Deterministic check (epsilon=0): fast path must match generic fallback bit-for-bit
    env_fast = Environment(mat.copy())
    env_gen = SubEnv(mat.copy())
    ag_fast = Agent(env_fast, var_epsilon=0.0, distance_multiplier=1.03)
    ag_gen = Agent(env_gen, var_epsilon=0.0, distance_multiplier=1.03)
    # Seed initial Q to exercise diagonal, cardinal, wall-bounce and terminal transitions
    ag_fast.hatQ[0, 0, 5] = 5.0   # diagonal SE -> (1, 1)
    ag_gen.hatQ[0, 0, 5] = 5.0
    ag_fast.hatQ[1, 1, 5] = 5.0   # diagonal SE -> (2, 2) = 1000 (terminal)
    ag_gen.hatQ[1, 1, 5] = 5.0
    ag_fast.learn(0.95, 25)
    ag_gen.learn(0.95, 25)
    assert np.array_equal(ag_fast.hatQ, ag_gen.hatQ)
    assert env_fast.sensors() == env_gen.sensors()

    # Reproducibility under np.random.seed with exploration
    np.random.seed(123)
    a1 = Agent(Environment(mat.copy()), var_epsilon=0.2, distance_multiplier=1.03)
    a1.learn(0.95, 500)
    np.random.seed(123)
    a2 = Agent(Environment(mat.copy()), var_epsilon=0.2, distance_multiplier=1.03)
    a2.learn(0.95, 500)
    assert np.array_equal(a1.hatQ, a2.hatQ)
    assert a1.hatQ[1, 1, 5] == pytest.approx(1000.0)

    # Strict guards on RL & svgconverter
    with pytest.raises(ValueError, match="trainCycles"):
        a1.learn(0.9, 3.5)
    with pytest.raises(ValueError, match="max_steps"):
        a1.show("c1", tmp_path, tmp_path, max_steps=10.5)
    with pytest.raises(ValueError, match="dpi"):
        a1.show("c1", tmp_path, tmp_path, dpi=float("nan"))
    with pytest.raises(ValueError, match="plot_dpi"):
        train_agent(mat, 0.1, 0.9, 5, tmp_path, tmp_path, None, "c1", 1.03, plot_dpi=float("inf"))
    with pytest.raises(ValueError, match="Timeout"):
        svgconverter._convert_single_svg(tmp_path / "a.svg", tmp_path / "a.png", "inkscape", dpi=60, timeout=float("nan"))
    with pytest.raises(ValueError, match="num_processes"):
        svgconverter.convert_all_svgs(tmp_path, dpi=60, num_processes=True)


def test_main_cli_headless_and_controls_parser(tmp_path, monkeypatch):
    assert pipeline_main.parse_controls_arg("0,0; 1,2; 4,5") == [(0, 0), (1, 2), (4, 5)]
    for bad in ("", "0,0", "0,0;bad", "-1,0;1,1", "0,1,2;3,4"):
        with pytest.raises(ValueError):
            pipeline_main.parse_controls_arg(bad)

    # Missing --output in headless mode must return exit code 1 without invoking Tkinter
    monkeypatch.setattr(pipeline_main.chfile, "choose_file", lambda: (_ for _ in ()).throw(AssertionError("Tk called")))
    monkeypatch.setattr(pipeline_main.chfile, "choose_folder", lambda: (_ for _ in ()).throw(AssertionError("Tk called")))
    assert pipeline_main.cli(["--no-gui"]) == 1
    assert pipeline_main.cli(["--input", str(tmp_path / "a.svg")]) == 1

    captured = {}

    def fake_run_pipeline(input_svg, output_dir, **kwargs):
        captured["input_svg"] = input_svg
        captured["output_dir"] = output_dir
        captured["kwargs"] = kwargs
        return {"status": "ok"}

    monkeypatch.setattr(pipeline_main, "run_pipeline", fake_run_pipeline)
    rc = pipeline_main.cli([
        "--input", str(tmp_path / "map.svg"),
        "--output", str(tmp_path / "out"),
        "--controls", "0,0;2,3",
        "--dpi", "90",
        "--train-cycles", "500",
        "--processes", "1",
        "--plot-dpi", "72",
        "--seed", "7",
        "--no-gui",
    ])
    assert rc == 0
    assert captured["kwargs"]["control_coords"] == [(0, 0), (2, 3)]
    assert captured["kwargs"]["dpi"] == 90.0
    assert captured["kwargs"]["trainCycles"] == 500
    assert captured["kwargs"]["show_results_gui"] is False
    assert captured["kwargs"]["plot_dpi"] == 72.0
    assert captured["kwargs"]["seed"] == 7


def test_svgusagetool_nested_group_inheritance_and_hidden_groups(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    (tmp_path / "filelist" / "filelist.toml").write_text('[files]\n"505.000" = -1.5\n', encoding="utf-8")
    (tmp_path / "output_svgs" / "505.000_nested.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<g id="outer1" fill="none" stroke="#111">'
        '  <g id="inner1" fill="#ff0000" stroke="none">'
        '    <rect id="r_inner_wins" width="10" height="10"/>'
        '  </g>'
        '  <rect id="r_outer_only" width="10" height="10"/>'
        '</g>'
        '<g id="outer_style" style="fill:none; stroke:#222">'
        '  <g id="inner_attr" fill="#00ff00">'
        '    <rect id="r_attr_over_parent_style" width="5" height="5"/>'
        '  </g>'
        '</g>'
        '<g id="hidden_display" display="none">'
        '  <g fill="#000"><rect id="r_disp_hidden" display="inline" width="5" height="5"/></g>'
        '  <line id="l_disp_hidden" x1="0" y1="0" x2="5" y2="5" stroke="#000"/>'
        '</g>'
        '<g id="hidden_vis" visibility="hidden">'
        '  <rect id="r_vis_hidden" fill="#000" width="5" height="5"/>'
        '  <rect id="r_vis_override" visibility="visible" fill="#000" width="5" height="5"/>'
        '</g>'
        "</svg>",
        encoding="utf-8",
    )
    svgusagetool.combine_svgs(str(tmp_path), str(tmp_path))
    import xml.etree.ElementTree as ET
    root = ET.fromstring((tmp_path / "combined_svgs" / "1_5.svg").read_text(encoding="utf-8"))
    by_id = {el.get("id"): el for el in root.iter() if el.get("id")}

    # Inner <g fill="#ff0000"> must override outer <g fill="none">
    assert by_id["r_inner_wins"].get("fill") == "black"
    # Direct child of outer stays stroke-only (fill="none")
    assert by_id["r_outer_only"].get("fill") == "none"
    assert by_id["r_outer_only"].get("stroke") == "black"
    # Child presentation attribute fill="#00ff00" beats outer inline style="fill:none"
    assert by_id["r_attr_over_parent_style"].get("fill") == "black"
    # display="none" hides entire subtree (even with child display="inline" or <line>)
    assert by_id["r_disp_hidden"].get("fill") == "none"
    assert by_id["r_disp_hidden"].get("stroke") == "none"
    assert by_id["l_disp_hidden"].get("fill") == "none"
    assert by_id["l_disp_hidden"].get("stroke") == "none"
    # visibility="hidden" hides descendants unless overridden by visibility="visible"
    assert by_id["r_vis_hidden"].get("fill") == "none"
    assert by_id["r_vis_hidden"].get("stroke") == "none"
    assert by_id["r_vis_override"].get("fill") == "black"


def test_scancontrols_unit_suffixed_shapes_and_multiprocess_seed_reproducibility(tmp_path):
    # 1. Unit-suffixed circle & rect coordinates in scancontrols.py
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    (tmp_path / "filelist" / "controls.toml").write_text(
        '[files]\n"704.000_num.svg" = "numbers"\n"703.000_ctrl.svg" = "controls"\n',
        encoding="utf-8",
    )
    (tmp_path / "output_svgs" / "704.000_num.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<text x="90px" y="10px">1</text>'
        '<text x="10mm" y="10mm">2</text>'
        "</svg>",
        encoding="utf-8",
    )
    (tmp_path / "output_svgs" / "703.000_ctrl.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><g><g stroke="#a0f">'
        '<rect id="near_two" x="8mm" y="8mm" width="4mm" height="4mm"/>'
        '<circle id="near_one" cx="90px" cy="10px" r="5px"/>'
        "</g></g></svg>",
        encoding="utf-8",
    )
    count = scancontrols.count_controls(str(tmp_path), str(tmp_path))
    assert count == 2
    assert "near_one" in (tmp_path / "controls" / "control1.svg").read_text(encoding="utf-8")
    assert "near_two" in (tmp_path / "controls" / "control2.svg").read_text(encoding="utf-8")

    # 2. Deterministic seed across single-process and multi-process Pool workers
    mat1 = np.array([[-99.0, -1.0, -1.0], [-1.0, -2.0, 1000.0]], dtype=float)
    mat2 = np.array([[-99.0, -2.0, -1.0], [-1.0, -1.0, 1000.0]], dtype=float)

    with pytest.raises(ValueError, match="seed"):
        agenttrainer.train_all_agents([mat1], 0.2, 0.9, [50], tmp_path, tmp_path, None, 1.03, num_processes=1, seed=True)
    with pytest.raises(ValueError, match="seed"):
        agenttrainer.train_all_agents([mat1], 0.2, 0.9, [50], tmp_path, tmp_path, None, 1.03, num_processes=1, seed=-1)
    with pytest.raises(ValueError, match="seed"):
        pipeline_main.run_pipeline(tmp_path / "x.svg", tmp_path / "out", seed=-5)

    t1, o1 = tmp_path / "t1", tmp_path / "o1"
    t2, o2 = tmp_path / "t2", tmp_path / "o2"
    agenttrainer.train_all_agents([mat1, mat2], 0.3, 0.95, [200, 200], t1, o1, None, 1.03, num_processes=1, plot_dpi=72, seed=42)
    agenttrainer.train_all_agents([mat1, mat2], 0.3, 0.95, [200, 200], t2, o2, None, 1.03, num_processes=2, plot_dpi=72, seed=42)
    assert np.array_equal(np.load(t1 / "control_1.npy"), np.load(t2 / "control_1.npy"))
    assert np.array_equal(np.load(t1 / "control_2.npy"), np.load(t2 / "control_2.npy"))


def test_svgextractor_skips_root_defs_reserved_stems_and_filechooser_lazy_tk(tmp_path, monkeypatch):
    svg = tmp_path / "map.svg"
    svg.write_text(
        '<svg id="ol_map_root" xmlns="http://www.w3.org/2000/svg">'
        '<defs id="defs2"><linearGradient id="water_grad"/><clipPath id="clip_area"><rect id="clip_box" width="5" height="5"/></clipPath></defs>'
        '<metadata id="metadata5"/>'
        '<clipPath id="top_clip"><rect width="2" height="2"/></clipPath>'
        '<g id="CON.layer"><rect width="2" height="2"/></g>'
        '<g id="501.000_road"><line x1="0" y1="0" x2="2" y2="2"/></g>'
        "</svg>",
        encoding="utf-8",
    )
    svgextractor.extract_svg_objects(svg, tmp_path)
    names = sorted(p.name for p in (tmp_path / "output_svgs").glob("*.svg"))
    assert names == ["501.000_road.svg", "svg_CON.layer.svg"]

    # filechooser must be importable headless and report clear error when tkinter is unavailable
    from code import filechooser
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tkinter" or name.startswith("tkinter."):
            raise ImportError("no tk")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="Tkinter"):
        filechooser.choose_file()
    with pytest.raises(RuntimeError, match="Tkinter"):
        filechooser.choose_folder()


def test_pngtocsv_zero_sign_results_guards_segment_coords_and_pipeline_failfast(tmp_path):
    # 1. pngtocsv must normalize 0.png to 0.0 (never negative zero -0.0)
    png_dir = tmp_path / "pngs"
    png_dir.mkdir()
    img0 = Image.new("L", (2, 2), 255)
    img0.putpixel((0, 0), 0)
    img0.save(png_dir / "0.png")
    csv_path = tmp_path / "zero.csv"
    mat = pngtocsv.combine_pngs_to_csv(png_dir, csv_path, background=-1.0)
    assert mat is not None
    assert mat[0, 0] == 0.0
    assert "-0.0" not in csv_path.read_text(encoding="utf-8")

    # 2. segment_matrices must reject float and string coordinates instead of silently truncating
    base = np.full((3, 3), -1.0)
    for bad_coords in ([(0.7, 0), (2, 2)], ["01", (2, 2)], [(0, 0), (1, 1.5)]):
        with pytest.raises(ValueError, match="Koordinate"):
            segment_matrices.generate_segment_matrices(base, bad_coords)

    # 3. saveresults & showresults validate controls_count, skip non-finite .npy and keep non-duplicate segment endpoints
    with pytest.raises(ValueError, match="controls_count"):
        saveresults.show_all_results(tmp_path, tmp_path / "out", tmp_path / "m.png", True, "out.png")
    with pytest.raises(ValueError, match="controls_count"):
        showresults.show_all_results(tmp_path, tmp_path / "out", tmp_path / "m.png", -1, None, 1, show=False)

    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    # Segment 1 ends at (0, 2) while segment 2 starts at (1, 0) (disconnected fallback)
    np.save(seg_dir / "path_control_1_optimal.npy", np.array([[0, 0], [0, 2]], dtype=float))
    np.save(seg_dir / "path_control_2_optimal.npy", np.array([[float("nan"), 0.0], [1.0, 1.0]], dtype=float))
    np.save(seg_dir / "path_control_3_optimal.npy", np.array([[1, 0], [2, 2]], dtype=float))
    saveresults.show_all_results(seg_dir, tmp_path / "out", tmp_path / "m.png", 4, "res.png", main_matrix=base, dpi=72)
    showresults.show_all_results(seg_dir, tmp_path / "out", tmp_path / "m.png", 4, base, 1, show=False, dpi=72)
    assert (tmp_path / "out" / "res.png").exists()
    assert (tmp_path / "out" / "all_controls.png").exists()

    # 4. main.run_pipeline fails fast on invalid gradient/gradientStart/num_processes before SVG/Inkscape stage
    for bad_kwargs in (
        {"gradient": float("nan")},
        {"gradient": True},
        {"gradientStart": float("inf")},
        {"num_processes": 0},
        {"num_processes": True},
    ):
        with pytest.raises(ValueError):
            pipeline_main.run_pipeline(tmp_path / "missing.svg", tmp_path / "out", **bad_kwargs)


def test_svgusagetool_respects_zero_opacity_and_fill_stroke_opacity(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "filelist" / "filelist.toml").write_text(
        '[files]\n"501.000" = -0.8\n',
        encoding="utf-8",
    )
    out_svgs = tmp_path / "output_svgs"
    out_svgs.mkdir()
    (out_svgs / "501.000_opacity.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<g opacity="0"><rect id="grp_hidden" fill="#000" opacity="1" width="5" height="5"/></g>'
        '<g style="opacity: 0%"><path id="grp_pct_hidden" fill="#000" d="M0 0 L5 5"/></g>'
        '<rect id="zero_op" style="opacity: 0" fill="#000" width="5" height="5"/>'
        '<rect id="zero_fill_op" fill="#000" fill-opacity="0" stroke="none" width="5" height="5"/>'
        '<line id="zero_stroke_op" x1="0" y1="0" x2="5" y2="5" stroke="#000" stroke-opacity="0"/>'
        '<g fill-opacity="0">'
        '<rect id="inherited_zero" fill="#000" stroke="none" width="5" height="5"/>'
        '<rect id="child_override" fill="#000" fill-opacity="1" stroke="none" width="5" height="5"/>'
        "</g>"
        "</svg>",
        encoding="utf-8",
    )

    svgusagetool.combine_svgs(str(tmp_path), str(tmp_path))
    import xml.etree.ElementTree as ET
    root = ET.fromstring((tmp_path / "combined_svgs" / "0_8.svg").read_text(encoding="utf-8"))
    by_id = {el.get("id"): el for el in root.iter() if el.get("id")}

    for hidden_id in ("grp_hidden", "grp_pct_hidden", "zero_op", "zero_fill_op", "zero_stroke_op", "inherited_zero"):
        assert by_id[hidden_id].get("fill") == "none", f"{hidden_id} must stay hidden"
        assert by_id[hidden_id].get("stroke") == "none", f"{hidden_id} must stay hidden"
    assert by_id["child_override"].get("fill") == "black"
    assert by_id["child_override"].get("opacity") == "1"


def test_scancontrols_style_priority_hidden_nodes_scientific_path_and_distances_guards(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    (tmp_path / "filelist" / "controls.toml").write_text(
        '[files]\n"704.000_num.svg" = "numbers"\n"703.000_ctrl.svg" = "controls"\n',
        encoding="utf-8",
    )
    # Hidden/defs <text> near (10,10) must NOT steal label 1 from visible <text> at (90,10)
    (tmp_path / "output_svgs" / "704.000_num.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<defs><text x="10" y="10">1</text></defs>'
        '<g display="none"><text x="10" y="10">1</text></g>'
        '<g opacity="0"><text x="10" y="10">1</text></g>'
        '<text x="90" y="10">1</text>'
        '<text x="10" y="10">2</text>'
        "</svg>",
        encoding="utf-8",
    )
    # First <g> has stroke="#a0f" overridden by inline style="stroke: none" -> must be skipped!
    # Active <g> contains a hidden control (display="none") and a scientific-notation path near (90,10)
    (tmp_path / "output_svgs" / "703.000_ctrl.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><g>'
        '<g id="fake_stroke" stroke="#a0f" style="stroke: none"><g id="wrong_ctrl"><circle cx="1" cy="1" r="1"/></g></g>'
        '<g id="real_stroke" stroke="none" style="stroke: #a0f">'
        '<g id="hidden_ctrl" display="none"><circle cx="50" cy="50" r="4"/></g>'
        '<g id="left_ctrl"><circle cx="10" cy="10" r="4"/></g>'
        '<g id="sci_right_ctrl"><path d="M 8.8e1 8e0 L 9.2e1 1.2e1"/></g>'
        "</g></g></svg>",
        encoding="utf-8",
    )

    count = scancontrols.count_controls(str(tmp_path), str(tmp_path))
    assert count == 2
    assert "sci_right_ctrl" in (tmp_path / "controls" / "control1.svg").read_text(encoding="utf-8")
    assert "left_ctrl" in (tmp_path / "controls" / "control2.svg").read_text(encoding="utf-8")

    # calculate_distances must validate coordinates and compute exact Euclidean distances
    assert segment_matrices.calculate_distances([(0, 0), (3, 4), (3, 9)]) == [pytest.approx(5.0), pytest.approx(5.0)]
    for bad in ([(True, 0), (1, 1)], [(float("nan"), 0), (1, 1)], ["01", (1, 1)], [(0, float("inf")), (1, 1)]):
        with pytest.raises(ValueError, match="Koordinate"):
            segment_matrices.calculate_distances(bad)


def test_svgextractor_root_attrs_bom_and_svgusagetool_fill_none_transparent_important_root_style(tmp_path):
    # 1. svgextractor: <svg name="map" xmlns:xlink="..."> + UTF-8 BOM must not crash new_tag()
    src_svg = tmp_path / "bom_xlink.svg"
    src_svg.write_text(
        '\ufeff<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'name="map" viewBox="0 0 20 10">'
        '<g id="501.000_road"><use xlink:href="#sym"/><path d="M0 0 L10 0"/></g>'
        "</svg>",
        encoding="utf-8",
    )
    svgextractor.extract_svg_objects(src_svg, tmp_path)
    extracted = (tmp_path / "output_svgs" / "501.000_road.svg").read_text(encoding="utf-8")
    assert 'name="map"' in extracted
    assert 'viewBox="0 0 20 10"' in extracted
    assert "xmlns:xlink" in extracted

    # 2. svgusagetool: fill="none" without stroke stays hidden, transparent / !important / CSS comments /
    #    root <svg> presentation styles / scientific-notation TOML values work cleanly
    (tmp_path / "filelist").mkdir()
    (tmp_path / "filelist" / "filelist.toml").write_text(
        '[files]\n"505.000" = -1.5\n"508.000" = -0.00001\n',
        encoding="utf-8",
    )
    out_svgs = tmp_path / "output_svgs"
    (out_svgs / "505.000_edge.svg").write_text(
        '\ufeff<svg xmlns="http://www.w3.org/2000/svg" fill="none" stroke="#123456">'
        '<path id="root_inherited_stroke" d="M0 0 L5 5"/>'
        '<rect id="artboard_no_stroke" fill="none" stroke="none" width="20" height="10"/>'
        '<g fill="none" stroke="">'
        '  <rect id="transparent_rect" fill="transparent" stroke="rgba(0, 0, 0, 0)" width="10" height="10"/>'
        '  <path id="important_stroke" style="/* cmt */ fill: none !important; stroke: #000 !important" d="M0 1 L5 1"/>'
        '  <path id="important_hidden" style="fill: transparent !important; stroke: none !important" d="M0 2 L5 2"/>'
        "</g>"
        "</svg>",
        encoding="utf-8",
    )
    # Direct <rect fill="none"> with NO stroke attribute on root without stroke must stay hidden
    (out_svgs / "505.000_plain.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<rect id="bare_fill_none" fill="none" width="20" height="10"/>'
        "</svg>",
        encoding="utf-8",
    )
    (out_svgs / "508.000_tiny.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><rect id="tiny_r" fill="#000" width="2" height="2"/></svg>',
        encoding="utf-8",
    )
    svgusagetool.combine_svgs(str(tmp_path), str(tmp_path))

    import xml.etree.ElementTree as ET
    root = ET.fromstring((tmp_path / "combined_svgs" / "1_5.svg").read_text(encoding="utf-8"))
    by_id = {el.get("id"): el for el in root.iter() if el.get("id")}
    assert by_id["root_inherited_stroke"].get("fill") == "none"
    assert by_id["root_inherited_stroke"].get("stroke") == "black"
    assert by_id["important_stroke"].get("fill") == "none"
    assert by_id["important_stroke"].get("stroke") == "black"
    for hidden_id in ("artboard_no_stroke", "transparent_rect", "important_hidden", "bare_fill_none"):
        assert by_id[hidden_id].get("fill") == "none", f"{hidden_id} must stay hidden"
        assert by_id[hidden_id].get("stroke") == "none", f"{hidden_id} must stay hidden"

    # Scientific notation value -1e-05 -> 0_00001.svg (compatible with pngtocsv FILENAME_RE)
    tiny_svg = tmp_path / "combined_svgs" / "0_00001.svg"
    assert tiny_svg.exists()
    assert pngtocsv.FILENAME_RE.match("0_00001.png") is not None


def test_scancontrols_transparent_stroke_main_temp_guards_and_nonsquare_map(tmp_path):
    # 1. scancontrols ignores stroke="transparent", stroke-opacity="0", and handles !important + BOM
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    (tmp_path / "filelist" / "controls.toml").write_text(
        '[files]\n"703.000_ctrl.svg" = "controls"\n',
        encoding="utf-8",
    )
    (tmp_path / "output_svgs" / "703.000_ctrl.svg").write_text(
        '\ufeff<svg xmlns="http://www.w3.org/2000/svg"><g>'
        '<g id="trans_stroke" stroke="transparent"><g id="skip1"><circle cx="1" cy="1" r="1"/></g></g>'
        '<g id="zero_op_stroke" stroke="#a0f" stroke-opacity="0"><g id="skip2"><circle cx="2" cy="2" r="1"/></g></g>'
        '<g id="real_imp_stroke" style="/* ok */ stroke: #a0f !important"><g id="keep1"><circle cx="5" cy="5" r="2"/></g></g>'
        "</g></svg>",
        encoding="utf-8",
    )
    assert scancontrols.count_controls(str(tmp_path), str(tmp_path)) == 1
    assert "keep1" in (tmp_path / "controls" / "control1.svg").read_text(encoding="utf-8")

    # 2. main.run_pipeline & cli reject blank --temp / --output and directory as --input
    map_svg = tmp_path / "map.svg"
    map_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="keine Datei"):
        pipeline_main.run_pipeline(tmp_path, tmp_path / "out")
    with pytest.raises(ValueError, match="temp_dir"):
        pipeline_main.run_pipeline(map_svg, tmp_path / "out", temp_dir="   ")
    with pytest.raises(ValueError, match="output_dir"):
        pipeline_main.run_pipeline(map_svg, "   ")
    assert pipeline_main.cli(["--input", str(map_svg), "--output", str(tmp_path / "out"), "--temp", " ", "--no-gui"]) == 1
    assert pipeline_main.cli(["--input", "  ", "--output", str(tmp_path / "out"), "--no-gui"]) == 1

    # 3. Non-square map (3 rows x 7 cols) end-to-end across pngtocsv -> segment_matrices -> RL -> results
    png_dir = tmp_path / "ns_pngs"
    png_dir.mkdir()
    im = Image.new("RGBA", (7, 3), (0, 0, 0, 0))  # PIL (width=7, height=3)
    im.putpixel((6, 2), (0, 0, 0, 255))  # x=6 (col 6), y=2 (row 2)
    im.save(png_dir / "0_5.png")
    mat = pngtocsv.combine_pngs_to_csv(png_dir, tmp_path / "ns.csv", background=-1.0)
    assert mat is not None and mat.shape == (3, 7)
    assert mat[2, 6] == pytest.approx(-0.5)

    seg_mats = segment_matrices.generate_segment_matrices(mat, [(0, 0), (2, 6)], gradient=0.05, gradientStart=0.8)
    assert len(seg_mats) == 1 and seg_mats[0].shape == (3, 7)
    t_dir, o_dir = tmp_path / "ns_t", tmp_path / "ns_o"
    bg = tmp_path / "ns_bg.png"
    Image.new("RGB", (14, 6), (240, 240, 240)).save(bg)  # scale_factor=2 -> (14, 6)
    agenttrainer.train_all_agents(seg_mats, 0.25, 0.95, [600], t_dir, o_dir, bg, 1.03, num_processes=1, plot_dpi=72, seed=11)
    assert (t_dir / "path_control_1_optimal.npy").exists()
    path = np.load(t_dir / "path_control_1_optimal.npy")
    assert tuple(path[0]) == (0, 0) and tuple(path[-1]) == (2, 6)
    showresults.show_all_results(t_dir, o_dir, bg, 2, mat, scale_factor=2, show=False, dpi=72)
    saveresults.show_all_results(t_dir, o_dir, bg, 2, "ns_combined.png", main_matrix=mat, dpi=72)
    assert (o_dir / "all_controls.png").exists()
    assert (o_dir / "ns_combined.png").exists()
    assert len(plt.get_fignums()) == 0


def test_svgusagetool_tiny_scientific_value_does_not_create_dotfile(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    (tmp_path / "filelist" / "filelist.toml").write_text('[files]\n"701.000" = -1e-13\n', encoding="utf-8")
    (tmp_path / "output_svgs" / "701.000_tiny.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><rect id="r1" width="5" height="5" fill="#111"/></svg>',
        encoding="utf-8",
    )
    svgusagetool.combine_svgs(str(tmp_path), str(tmp_path))
    assert not (tmp_path / "combined_svgs" / ".svg").exists()
    assert (tmp_path / "combined_svgs" / "0.svg").exists()


def test_scancontrols_relative_path_commands_arcs_polygons_and_hidden_children(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    (tmp_path / "filelist" / "controls.toml").write_text(
        '[files]\n"704.000_num.svg" = "numbers"\n"703.000_ctrl.svg" = "controls"\n',
        encoding="utf-8",
    )
    # Control numbers positioned at (110, 200), (210, 50), (310, 120), (410, 310)
    (tmp_path / "output_svgs" / "704.000_num.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<text x="110" y="200">1</text>'
        '<text x="210" y="50">2</text>'
        '<text x="310" y="120">3</text>'
        '<text x="410" y="310">4</text>'
        "</svg>",
        encoding="utf-8",
    )
    # Reverse document order to prove accurate center calculation:
    # - poly_4: <polygon> centered at (410, 310)
    # - hv_3: M + H/V/h/v relative single-axis path centered at (310, 120)
    # - rel_ml_2: relative m/l/c path centered at (210, 50) + hidden decoy child near (110, 200)
    # - arc_1: two-arc circle with compact SVG flags (1020 = large=1, sweep=0, dx=20) centered at (110, 200)
    (tmp_path / "output_svgs" / "703.000_ctrl.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><g><g stroke="#a0f">'
        '<g id="poly_4"><polygon points="400,300 420,300 420,320 400,320"/></g>'
        '<g id="hv_3"><path d="M 300 110 H 320 V 130 h -20 z"/></g>'
        '<g id="rel_ml_2">'
        '  <circle display="none" cx="110" cy="200" r="5"/>'
        '  <path d="m 200,40 l 20,0 0,20 -20,0 z"/>'
        "</g>"
        '<g id="arc_1"><path d="M 100,200 a 10,10 0 1020,0 a 10,10 0 10-20,0 z"/></g>'
        "</g></g></svg>",
        encoding="utf-8",
    )

    assert scancontrols.count_controls(str(tmp_path), str(tmp_path)) == 4
    assert "arc_1" in (tmp_path / "controls" / "control1.svg").read_text(encoding="utf-8")
    assert "rel_ml_2" in (tmp_path / "controls" / "control2.svg").read_text(encoding="utf-8")
    assert "hv_3" in (tmp_path / "controls" / "control3.svg").read_text(encoding="utf-8")
    assert "poly_4" in (tmp_path / "controls" / "control4.svg").read_text(encoding="utf-8")


def test_scancontrols_applies_svg_transforms_and_preserves_ancestor_layer_transforms(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    (tmp_path / "filelist" / "controls.toml").write_text(
        '[files]\n"704.000_num.svg" = "numbers"\n"703.000_ctrl.svg" = "controls"\n',
        encoding="utf-8",
    )
    # Number 1 positioned via PDF-to-SVG matrix(1 0 0 1 250 100); Number 2 via parent <g translate>
    (tmp_path / "output_svgs" / "704.000_num.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<text transform="matrix(1 0 0 1 250 100)">1</text>'
        '<g transform="translate(20, 40)"><text x="10" y="10">2</text></g>'
        "</svg>",
        encoding="utf-8",
    )
    # Top layer shifts everything by translate(200, 50); ctrl_a at local (50, 50) -> global (250, 100) = #1!
    # ctrl_b rotated/translated to global (30, 50) = #2!
    (tmp_path / "output_svgs" / "703.000_ctrl.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<g id="layer_top" transform="translate(200, 50)">'
        '  <g id="stroke_grp" stroke="#a0f">'
        '    <g id="ctrl_b" transform="translate(-170, 0)"><circle cx="0" cy="0" r="5"/></g>'
        '    <g id="ctrl_a"><path d="M 45 45 L 55 55"/></g>'
        "  </g>"
        "</g>"
        "</svg>",
        encoding="utf-8",
    )

    assert scancontrols.count_controls(str(tmp_path), str(tmp_path)) == 2
    c1 = (tmp_path / "controls" / "control1.svg").read_text(encoding="utf-8")
    c2 = (tmp_path / "controls" / "control2.svg").read_text(encoding="utf-8")
    assert "ctrl_a" in c1
    assert "ctrl_b" in c2
    # Exported control SVGs must retain ancestor <g transform="translate(200, 50)">
    assert 'transform="translate(200, 50)"' in c1
    assert 'transform="translate(200, 50)"' in c2


def test_svgusagetool_merges_values_colliding_on_normalized_filename(tmp_path):
    (tmp_path / "filelist").mkdir()
    (tmp_path / "output_svgs").mkdir()
    # -1e-13 and 0 both normalize to 0.svg; -20.0 and 20.0 to 20_0.svg; -0.8 and 0.8 to 0_8.svg
    (tmp_path / "filelist" / "filelist.toml").write_text(
        '[files]\n"701.000" = -1e-13\n"702.000" = 0\n"501.000" = -20.0\n"502.000" = 20.0\n"503.000" = -0.8\n"504.000" = 0.8\n',
        encoding="utf-8",
    )
    for fname, rid in [
        ("701.000_a.svg", "zero_sci"),
        ("702.000_b.svg", "zero_int"),
        ("501.000_a.svg", "neg_20"),
        ("502.000_b.svg", "pos_20"),
        ("503.000_a.svg", "neg_08"),
        ("504.000_b.svg", "pos_08"),
    ]:
        (tmp_path / "output_svgs" / fname).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg"><rect id="{rid}" width="5" height="5" fill="#111"/></svg>',
            encoding="utf-8",
        )

    svgusagetool.combine_svgs(str(tmp_path), str(tmp_path))
    z = (tmp_path / "combined_svgs" / "0.svg").read_text(encoding="utf-8")
    assert "zero_sci" in z and "zero_int" in z
    t = (tmp_path / "combined_svgs" / "20_0.svg").read_text(encoding="utf-8")
    assert "neg_20" in t and "pos_20" in t
    e = (tmp_path / "combined_svgs" / "0_8.svg").read_text(encoding="utf-8")
    assert "neg_08" in e and "pos_08" in e





