"""The Nefes Plotly theme + complex-matrix viewers: structure and integrity."""

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import pytest
from plotly.subplots import make_subplots

import nefes
from nefes.elements import catalog as cat
from nefes.plotting import (
    COLORWAY,
    DARK,
    FONT_FAMILY,
    LIGHT,
    NEFES_TEMPLATE_NAME,
    nefes_template,
    palette,
    plot_complex_matrix,
    plot_scattering_matrix,
    plot_spectrum,
    plot_transfer_matrix,
    scattering_axis_labels,
    set_theme,
    theme_mode,
    use_nefes_theme,
)


@pytest.fixture(autouse=True)
def _restore_theme():
    #  every test starts light and leaves the process as it found it
    mode = theme_mode()
    default = pio.templates.default
    set_theme("light")
    yield
    set_theme(mode)
    pio.templates.default = default


def _rand_matrix(n_freq=16, n=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_freq, n, n)) + 1j * rng.standard_normal((n_freq, n, n))


def test_template_registered_on_import():
    # importing nefes.plotting must register the template without touching default
    assert NEFES_TEMPLATE_NAME in pio.templates


def test_nefes_template_is_well_formed():
    tmpl = nefes_template()
    assert isinstance(tmpl, go.layout.Template)
    assert tuple(tmpl.layout.colorway) == tuple(COLORWAY)
    assert tmpl.layout.paper_bgcolor == "#ffffff"
    # hairline grid, no zero line: the deliberate "modern" choices
    assert tmpl.layout.xaxis.zeroline is False
    assert tmpl.layout.yaxis.showgrid is True
    assert tmpl.layout.font.family == FONT_FAMILY
    assert tmpl.layout.title.font.family == FONT_FAMILY
    assert tmpl.layout.title.font.size == 16
    assert tmpl.layout.title.font.weight == "bold"
    assert tmpl.layout.title.x == 0.5
    assert tmpl.layout.title.xanchor == "center"
    assert tmpl.layout.xaxis.linecolor == "#cbd2d9"
    assert tmpl.layout.xaxis.tickcolor == "#cbd2d9"
    assert tmpl.layout.xaxis.tickfont.size == 13
    assert tmpl.layout.xaxis.title.standoff == 6
    assert tmpl.layout.annotationdefaults.yshift == 6


def test_subplot_titles_are_lifted_off_their_panel():
    """Plotly seats a subplot title on the panel edge; the template lifts it a little.

    The annotation carries no ``yshift`` of its own, which is what lets the template's
    default through.
    """
    fig = make_subplots(rows=2, cols=1, subplot_titles=("magnitude", "phase"))
    assert [a.text for a in fig.layout.annotations] == ["magnitude", "phase"]
    assert all(a.yshift is None for a in fig.layout.annotations)
    assert nefes_template().layout.annotationdefaults.yshift == 6


def test_topology_arrows_keep_their_own_placement():
    """An edge arrow points at its node, so it opts out of the annotation lift."""
    net = nefes.Network(
        nefes.perfect_gas(287.0, 1.4),
        nodes=[cat.total_pressure_inlet(1.1e5, 300.0), cat.pressure_outlet(1.0e5, 300.0)],
        edges=[(0, 1, 1.0e-3)],
    )
    arrows = [a for a in net.plot().layout.annotations if a.showarrow]
    assert arrows and all(a.yshift == 0 for a in arrows)


def test_both_modes_are_registered():
    assert "nefes-light" in pio.templates
    assert "nefes-dark" in pio.templates
    assert pio.templates["nefes-light"].layout.paper_bgcolor == LIGHT.paper
    assert pio.templates["nefes-dark"].layout.paper_bgcolor == DARK.paper


def test_set_theme_switches_the_alias_and_the_default():
    set_theme("dark")
    assert theme_mode() == "dark"
    assert palette() is DARK
    assert pio.templates[NEFES_TEMPLATE_NAME].layout.paper_bgcolor == DARK.paper
    assert pio.templates.default == NEFES_TEMPLATE_NAME
    set_theme("light")
    assert palette() is LIGHT
    assert pio.templates[NEFES_TEMPLATE_NAME].layout.paper_bgcolor == "#ffffff"


def test_light_mode_is_on_white():
    assert LIGHT.paper == "#ffffff"
    assert LIGHT.plot == "#ffffff"


def test_set_theme_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="unknown theme mode"):
        set_theme("sepia")


def test_shipped_figures_follow_the_mode_without_a_theme_call():
    #  no use_nefes_theme(): the plotting routines carry the theme themselves
    freqs, growth = np.array([100.0, 250.0]), np.array([-3.0, 2.0])
    assert plot_spectrum(freqs, growth).layout.template.layout.paper_bgcolor == LIGHT.paper
    set_theme("dark")
    fig = plot_spectrum(freqs, growth)
    assert fig.layout.template.layout.paper_bgcolor == DARK.paper
    #  markers pick up the dark colorway, not the light one
    assert fig.data[0].marker.color == DARK.stable


def test_dark_mode_reads_on_its_background():
    #  every categorical colour must be lighter than the dark plotting area
    def _luma(hexstr):
        h = hexstr.lstrip("#")
        r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    assert all(_luma(c) > _luma(DARK.plot) + 60 for c in DARK.colorway)
    assert all(_luma(c) < _luma(LIGHT.plot) - 60 for c in LIGHT.colorway)


def test_use_nefes_theme_sets_default():
    prev = pio.templates.default
    try:
        name = use_nefes_theme()
        assert name == NEFES_TEMPLATE_NAME
        assert pio.templates.default == NEFES_TEMPLATE_NAME
    finally:
        pio.templates.default = prev


@pytest.mark.parametrize("p", [LIGHT, DARK])
def test_palette_entries_are_unique_hex(p):
    assert len(p.colorway) == len(set(p.colorway))
    assert all(c.startswith("#") and len(c) == 7 for c in p.colorway)
    assert len(p.colorway) == len(COLORWAY)


# -- complex-matrix viewers -------------------------------------------------


def test_flat_layout_is_default_for_2x2():
    freqs = np.linspace(50, 1500, 16)
    fig = plot_complex_matrix(_rand_matrix(16, 2), freqs)
    assert isinstance(fig, go.Figure)
    # flat: 2 rows x 4 entries, two traces (mag, phase) per entry
    assert len(fig.data) == 2 * 4
    # magnitudes are non-negative; the top-row traces carry |.|
    mags = [tr for tr in fig.data if np.all(np.asarray(tr.y) >= 0)]
    assert len(mags) >= 4


def test_grid_layout_is_default_for_3x3():
    freqs = np.linspace(50, 1500, 16)
    fig = plot_complex_matrix(_rand_matrix(16, 3), freqs)
    # grid: an entry-shaped 3x3 of (mag-over-phase) cells -> 6 subplot rows x 3 cols
    assert len(fig.data) == 2 * 9  # mag + phase per entry
    assert len(list(fig.select_yaxes())) == 2 * 3 * 3  # 18 panels (6 rows x 3 cols)


def test_entries_subset_limits_traces():
    freqs = np.linspace(50, 1500, 16)
    fig = plot_complex_matrix(_rand_matrix(16, 3), freqs, entries=[(0, 0), (2, 1)], layout="grid")
    assert len(fig.data) == 2 * 2  # only the two requested entries


def test_overlay_two_datasets_adds_legend_groups():
    freqs = np.linspace(50, 1500, 16)
    A, B = _rand_matrix(16, 2, seed=1), _rand_matrix(16, 2, seed=2)
    fig = plot_complex_matrix([A, B], freqs, names=["model", "meas"])
    assert len(fig.data) == 2 * (2 * 4)  # two datasets
    legend_names = {tr.legendgroup for tr in fig.data}
    assert legend_names == {"model", "meas"}


def test_transfer_preset_accepts_explicit_labels():
    # the free plotter only names axes from explicit symbols (it cannot convert the
    # matrix); primitive symbols read column (input) -> row (output).  Labels are
    # LaTeX fragments and the plotter composes them into a MathJax entry title.
    freqs = np.linspace(50, 1500, 16)
    prim = (r"p'/\rho c", r"u'", r"\rho' c/\rho")
    fig = plot_transfer_matrix(_rand_matrix(16, 3), freqs, labels=prim)
    titles = {a.text for a in fig.layout.annotations}
    assert r"$u' \to u'$" in titles  # diagonal
    assert r"$p'/\rho c \to u'$" in titles  # (1,0): input p'/ρc -> output u'
    assert r"$\rho' c/\rho \to \rho' c/\rho$" in titles


def test_phase_in_degrees_scales_axis():
    freqs = np.linspace(50, 1500, 16)
    M = _rand_matrix(16, 2)
    deg = plot_complex_matrix(M, freqs, phase="deg")
    # some phase trace should exceed pi in magnitude once scaled to degrees
    assert any(np.max(np.abs(tr.y)) > np.pi for tr in deg.data)


def test_scattering_preset_runs():
    freqs = np.linspace(50, 1500, 16)
    fig = plot_scattering_matrix(_rand_matrix(16, 3), freqs)
    assert isinstance(fig, go.Figure)


def test_shape_validation():
    freqs = np.linspace(50, 1500, 16)
    with pytest.raises(ValueError):
        plot_complex_matrix(np.zeros((16, 3), dtype=complex), freqs)  # not (n_freq, n_row, n_col)
    with pytest.raises(ValueError):
        plot_complex_matrix(_rand_matrix(16, 3), np.linspace(0, 1, 8))  # freq mismatch


def test_rectangular_matrix_supported():
    # a rectangular (n_freq, n_row, n_col) stack -- e.g. a multiport scattering matrix -- plots
    freqs = np.linspace(50, 1500, 16)
    fig = plot_complex_matrix(np.zeros((16, 5, 4), dtype=complex), freqs)
    assert isinstance(fig, go.Figure)


# -- edge-subscripted, direction-aware labels -------------------------------


def _sub(sym, idx):
    return f"{{{sym}}}_{{{idx}}}"  # LaTeX subscript fragment, matching complex_matrix._sub


def test_entry_titles_read_input_to_output():
    # No edges: titles read column (input) -> row (output), so the full 3x3 carries
    # both orderings of an off-diagonal pair.  Titles are MathJax strings.
    freqs = np.linspace(50, 1500, 16)
    fig = plot_transfer_matrix(_rand_matrix(16, 3), freqs)  # default labels (f, g, h)
    titles = {a.text for a in fig.layout.annotations}
    assert {r"$f \to f$", r"$g \to f$", r"$f \to g$", r"$h \to h$"} <= titles


def test_edges_subscript_entry_titles():
    # The TODO case: a transfer matrix between edges 1 and 2 must read f_1 -> f_2,
    # with the input edge on the left and the output edge on the right.
    freqs = np.linspace(50, 1500, 16)
    fig = plot_transfer_matrix(_rand_matrix(16, 3), freqs, edges=(1, 2))  # default labels (f, g, h)
    titles = {a.text for a in fig.layout.annotations}
    assert f"${_sub('f', 1)} \\to {_sub('f', 2)}$" in titles  # diagonal (0,0)
    assert f"${_sub('g', 1)} \\to {_sub('f', 2)}$" in titles  # (0,1): input g at 1 -> output f at 2
    assert f"${_sub('f', 1)} \\to {_sub('g', 2)}$" in titles  # (1,0): input f at 1 -> output g at 2


def test_explicit_row_col_labels_override():
    freqs = np.linspace(50, 1500, 16)
    fig = plot_complex_matrix(_rand_matrix(16, 2), freqs, row_labels=["out0", "out1"], col_labels=["in0", "in1"])
    titles = {a.text for a in fig.layout.annotations}
    assert r"$in1 \to out0$" in titles  # entry (0,1): col 1 -> row 0


def test_scattering_axis_labels_tag_their_own_station():
    incoming = [("a", 0), ("b", 1)]  # f at station a, g at station b
    outgoing = [("a", 1), ("b", 0)]  # g at station a, f at station b
    row, col = scattering_axis_labels(incoming, outgoing, edges=(0, 2))
    assert col == [_sub("f", 0), _sub("g", 2)]
    assert row == [_sub("g", 0), _sub("f", 2)]


def test_scattering_preset_partition_labels_entries():
    freqs = np.linspace(50, 1500, 16)
    inc, out = [("a", 0), ("b", 1)], [("a", 1), ("b", 0)]
    fig = plot_scattering_matrix(_rand_matrix(16, 2), freqs, edges=(0, 2), partition=(inc, out))
    titles = {a.text for a in fig.layout.annotations}
    assert f"${_sub('f', 0)} \\to {_sub('g', 0)}$" in titles  # (0,0): incoming f_a -> outgoing g_a


# -- magnitude axis scaling -------------------------------------------------


def test_preset_mag_range_rule():
    from nefes.plotting.complex_matrix import _preset_mag_range

    assert _preset_mag_range(0.4 * np.ones((4, 2, 2), dtype=complex)) == pytest.approx((0.0, 1.05))
    assert _preset_mag_range(3.0 * np.ones((4, 2, 2), dtype=complex)) == pytest.approx((0.0, 3.15))


def test_explicit_mag_range_sets_every_magnitude_axis():
    freqs = np.linspace(50, 1500, 16)
    fig = plot_complex_matrix(_rand_matrix(16, 2), freqs, mag_range=(0.0, 1.0))
    ranges = [tuple(ax.range) for ax in fig.select_yaxes() if ax.range is not None]
    assert ranges.count((0.0, 1.0)) == 4  # one magnitude panel per 2x2 entry


def test_scattering_preset_uses_unit_band_when_subunit():
    freqs = np.linspace(50, 1500, 16)
    M = 0.5 * np.ones((16, 2, 2), dtype=complex)  # nothing exceeds 1
    fig = plot_scattering_matrix(M, freqs)
    ranges = [tuple(ax.range) for ax in fig.select_yaxes() if ax.range is not None]
    assert (0.0, 1.05) in ranges
