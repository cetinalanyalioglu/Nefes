"""UI-export (YAML) loader: thermo-model selection, new elements, reacting wiring.

The loader (:mod:`nefes.io.yaml_in`) is the contract between the Nemo tool and the
solver.  These tests cover the additions that bring it in step with the catalog: the
``thermoModel`` selector (perfect gas vs equilibrium), the string-encoded compositions,
the per-edge frozen/equilibrium closure (auto-from-flames + explicit override), the
inlet ``inherit`` acoustic default, and the new HeatReleaseFlame / MassSource /
EquilibriumFlame elements.  The reacting cases need the bundled mechanism data.
"""

import os

import pytest
import yaml

from nefes.assembly.recover import ES_HT, ES_MDOT, ES_RHO, ES_T, ES_U
from nefes.io import load_case, save_case
from nefes.io.yaml_in import _parse_composition
from nefes.solver.report import states_table
from nefes.thermo.api import EQ_FROZEN, EQ_KERNEL, EQ_MARKER, PERFECT_GAS

MECH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "nefes", "thermo", "data", "h2o2.yaml")
# Stoichiometric H2/air as a single premixed feed (mole basis).
H2_AIR = "H2:1.0, O2:0.5, N2:1.88"


# --------------------------------------------------------------------------- #
# helpers: assemble the UI save-file payload the loader consumes
# --------------------------------------------------------------------------- #
def _node(nid, ntype, index, **attrs):
    attrs["index"] = index
    return {"id": nid, "type": ntype, "attributes": attrs}


def _edge(eid, src, tgt, sp, tp, index, area, **attrs):
    attrs.update({"index": index, "area": area})
    return {
        "id": eid,
        "source": src,
        "target": tgt,
        "sourceHandle": f"{src}-port-{sp}",
        "targetHandle": f"{tgt}-port-{tp}",
        "type": "flow",
        "attributes": attrs,
    }


def _dump(tmp_path, name, global_attrs, nodes, edges):
    doc = {
        "version": "2.0.0",
        "model": {"id": "nefes", "globalAttributes": global_attrs, "nodes": nodes, "edges": edges},
    }
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc))
    return str(path)


def _series_reacting(tmp_path, edge0_model="auto", edge1_model="auto", name="reacting.yaml"):
    """inlet(H2/air) -> EquilibriumFlame -> outlet, on the equilibrium model."""
    g = {
        "thermoModel": "equilibrium",
        "mechanismFile": MECH,
        "species": "H2, O2, N2, H2O, OH, H, O, HO2",
        "equilibriumTInit": 2500.0,
        "frozenTInit": 300.0,
        "referencePressure": 101325.0,
        "referenceTemperature": 300.0,
        "referenceMassFlow": 1.0,
    }
    nodes = [
        _node("in", "MassFlowInlet", 0, label="fuel-air", massFlowRate=1.0, totalTemperature=300.0, composition=H2_AIR),
        _node("flame", "EquilibriumFlame", 1, label="flame"),
        _node(
            "out",
            "PressureOutlet",
            2,
            label="out",
            pressure=101325.0,
            backflowTotalTemperature=300.0,
            composition=H2_AIR,
        ),
    ]
    edges = [
        _edge("e1", "in", "flame", 0, 0, 0, 0.05, thermoModel=edge0_model),
        _edge("e2", "flame", "out", 1, 0, 1, 0.05, thermoModel=edge1_model),
    ]
    return _dump(tmp_path, name, g, nodes, edges)


# --------------------------------------------------------------------------- #
# 1. composition string parser
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text,expected",
    [
        ("O2:0.21, N2:0.79", {"O2": 0.21, "N2": 0.79}),
        ("CH4 1.0", {"CH4": 1.0}),
        ("H2=2, O2=1", {"H2": 2.0, "O2": 1.0}),
        ('{"O2": 0.21, "N2": 0.79}', {"O2": 0.21, "N2": 0.79}),
        ("", None),
        (None, None),
        # a NASA-Glenn name carrying a comma of its own, alone and beside another entry
        ("C8H18,n-octane:1", {"C8H18,n-octane": 1.0}),
        ("C8H18,n-octane:0.4, O2:0.6", {"C8H18,n-octane": 0.4, "O2": 0.6}),
        ("B2H3,db:0.5,\nC2H2,acetylene:0.5", {"B2H3,db": 0.5, "C2H2,acetylene": 0.5}),
        ("CH4:1e-3, O2:.5", {"CH4": 1e-3, "O2": 0.5}),
    ],
)
def test_parse_composition(text, expected):
    assert _parse_composition(text) == expected


def test_composition_with_comma_in_name_round_trips(tmp_path):
    """A fuel whose species name contains a comma survives ``save_case`` -> ``load_case``.

    Ninety-five of the vendored species carry a comma in their name, and the composition is
    written as one ``name:fraction`` string, so a reader that split the string on commas broke
    every case built on one of them.
    """
    from nefes.elements import catalog as cat
    from nefes.io import load_case, save_case
    from nefes.shell.network import Network
    from nefes.thermo import equilibrium

    net = Network(gas=equilibrium())
    fuel = net.add(cat.mass_flow_inlet(mdot=0.05, Tt=300.0, composition={"C8H18,n-octane": 1.0}))
    duct = net.add(cat.duct(length=0.2))
    out = net.add(cat.pressure_outlet(p=101325.0))
    net.connect(fuel, duct, 0.01)
    net.connect(duct, out, 0.01)

    path = tmp_path / "octane.yaml"
    save_case(net, str(path))
    assert "C8H18,n-octane" in path.read_text()
    reloaded = load_case(str(path))
    assert len(reloaded._elements) == len(net._elements)
    assert reloaded._elements[0].composition_spec == {"C8H18,n-octane": 1.0}


def test_parse_composition_rejects_garbage():
    with pytest.raises(ValueError):
        _parse_composition("O2 0.21 extra")


# --------------------------------------------------------------------------- #
# 2. perfect gas: new elements + inlet acoustic default
# --------------------------------------------------------------------------- #
def test_perfect_gas_heat_release_and_mass_source(tmp_path):
    g = {
        "thermoModel": "perfect_gas",
        "gasConstant": 287.0,
        "heatCapacityRatio": 1.4,
        "referencePressure": 101325.0,
        "referenceTemperature": 300.0,
        "referenceMassFlow": 10.0,
    }
    nodes = [
        _node("in", "MassFlowInlet", 0, label="air", massFlowRate=10.0, totalTemperature=300.0, boundaryType="inherit"),
        _node("flame", "HeatReleaseFlame", 1, label="burner", heatRelease=2.0e6),
        _node(
            "src", "MassSource", 2, label="inject", massFlowRate=0.5, injectionTemperature=400.0, injectionVelocity=0.0
        ),
        _node("out", "PressureOutlet", 3, label="out", pressure=100000.0, backflowTotalTemperature=300.0),
    ]
    edges = [
        _edge("e1", "in", "flame", 0, 0, 0, 0.05),
        _edge("e2", "flame", "src", 1, 0, 1, 0.05),
        _edge("e3", "src", "out", 1, 0, 2, 0.05),
    ]
    net = load_case(_dump(tmp_path, "pg.yaml", g, nodes, edges))
    assert net.gas.model_id == PERFECT_GAS
    # the inlet "inherit" acoustic default keeps the linearized mean BC (no stamp)
    assert net._elements[0].perturbation_bc is None
    # perfect gas: every edge follows the gas default (no per-edge override)
    assert net._edge_models == [None, None, None]
    sol = net.solve()
    assert sol.converged
    est = states_table(net.compile(), sol.x)
    cp = 1.4 * 287.0 / 0.4
    # the inlet total temperature is preserved at 300 K
    assert float(est[ES_HT, 0]) / cp == pytest.approx(300.0, rel=1e-3)
    # the steady flame raises the total temperature by Qdot/(mdot cp)
    assert float(est[ES_HT, 1]) / cp == pytest.approx(300.0 + 2.0e6 / (10.0 * cp), rel=1e-3)
    # the mass source adds 0.5 kg/s
    assert float(est[ES_MDOT, 2]) == pytest.approx(10.5, rel=1e-9)


def test_inlet_inherit_vs_explicit_bc(tmp_path):
    """The UI 'inherit' inlet default -> no perturbation stamp; an explicit kind stamps."""
    g = {
        "thermoModel": "perfect_gas",
        "gasConstant": 287.0,
        "heatCapacityRatio": 1.4,
        "referencePressure": 101325.0,
        "referenceTemperature": 300.0,
        "referenceMassFlow": 1.0,
    }

    def _case(btype):
        nodes = [
            _node(
                "in",
                "TotalPressureInlet",
                0,
                label="in",
                totalPressure=120000.0,
                totalTemperature=300.0,
                boundaryType=btype,
            ),
            _node("out", "PressureOutlet", 1, label="out", pressure=101325.0, backflowTotalTemperature=300.0),
        ]
        edges = [_edge("e1", "in", "out", 0, 0, 0, 0.02)]
        return load_case(_dump(tmp_path, f"bc_{btype}.yaml", g, nodes, edges))

    assert _case("inherit")._elements[0].perturbation_bc is None
    assert _case("rigid")._elements[0].perturbation_bc.kind == "hard_wall"
    assert _case("open")._elements[0].perturbation_bc.kind == "open_end"


# --------------------------------------------------------------------------- #
# 3. reacting: composition + auto edge closure + solve
# --------------------------------------------------------------------------- #
def test_reacting_auto_edge_models_and_ignition(tmp_path):
    net = load_case(_series_reacting(tmp_path))
    assert net.gas.model_id == EQ_KERNEL
    # auto: defer to the orientation-proof marker closure (EQ_MARKER on every edge + the marker)
    assert net._edge_models == [None, None]
    prob = net.compile()
    assert prob.edge_model.tolist() == [EQ_MARKER, EQ_MARKER] and prob.marker_row == 3 + prob.n_elem
    sol = net.solve()
    assert sol.converged
    est = states_table(net.compile(), sol.x)
    assert float(est[ES_T, 0]) == pytest.approx(300.0, abs=1.0)  # unburnt (marker ~ 0 -> frozen)
    assert float(est[ES_T, 1]) > 2000.0  # burnt (marker ~ 1 -> equilibrium)
    assert float(est[ES_RHO, 0] / est[ES_RHO, 1]) > 5.0  # dilatation
    # one feed stream, discovered from the inlet composition
    assert list(net.compile().scalar_names) == ["fuel-air"]


def test_reacting_explicit_edge_override(tmp_path):
    net = load_case(_series_reacting(tmp_path, edge0_model="frozen", edge1_model="equilibrium", name="ovr.yaml"))
    assert net._edge_models == [EQ_FROZEN, EQ_KERNEL]


def test_reacting_no_flame_is_equilibrium_everywhere(tmp_path):
    """With no flame, every 'auto' edge is equilibrium (the base reacting model)."""
    g = {
        "thermoModel": "equilibrium",
        "mechanismFile": MECH,
        "species": "H2, O2, N2, H2O, OH, H, O, HO2",
        "referencePressure": 101325.0,
        "referenceTemperature": 300.0,
        "referenceMassFlow": 1.0,
    }
    nodes = [
        _node("in", "MassFlowInlet", 0, label="air", massFlowRate=1.0, totalTemperature=300.0, composition="N2:1.0"),
        _node(
            "out",
            "PressureOutlet",
            1,
            label="out",
            pressure=101325.0,
            backflowTotalTemperature=300.0,
            composition="N2:1.0",
        ),
    ]
    edges = [_edge("e1", "in", "out", 0, 0, 0, 0.05)]
    net = load_case(_dump(tmp_path, "noflame.yaml", g, nodes, edges))
    # no flame -> not marker-gated; every auto edge is plain equilibrium (the base reacting model)
    assert net._edge_models == [None]
    assert net.compile().edge_model.tolist() == [EQ_KERNEL]


def test_reacting_burnt_matches_standalone_equilibrium(tmp_path):
    from nefes.chem.composition import resolve_composition
    from nefes.thermo import SpeciesSet, Thermo

    net = load_case(_series_reacting(tmp_path, name="ref.yaml"))
    sol = net.solve()
    est = states_table(net.compile(), sol.x)

    lib = SpeciesSet.from_cantera(MECH).subset(["H2", "O2", "N2", "H2O", "OH", "H", "O", "HO2"])
    gas = Thermo(lib)
    Y, Z = resolve_composition(lib, {"H2": 1.0, "O2": 0.5, "N2": 1.88}, basis="mole")
    # the recovered burnt T is the *static* temperature, so compare against the HP
    # solve at the *static* enthalpy h = h_t - u^2/2 (the KE-coupled closure).
    h_static = float(est[ES_HT, 1]) - 0.5 * float(est[ES_U, 1]) ** 2
    ref = gas.equilibrate_HP(Z, h_static, float(est[1, 1]))  # at the burnt static pressure (ES_P row 1)
    assert float(est[ES_T, 1]) == pytest.approx(ref.T, rel=1e-3)


# --------------------------------------------------------------------------- #
# 4. reacting error paths
# --------------------------------------------------------------------------- #
def test_reacting_auto_without_feed_composition_is_rejected(tmp_path):
    # Default species="auto" derives the slate from the feed compositions; with no feed
    # composition anywhere there is nothing to derive the element pool from.
    g = {"thermoModel": "equilibrium"}  # species defaults to "auto"
    nodes = [_node("in", "MassFlowInlet", 0, massFlowRate=1.0, totalTemperature=300.0)]  # no composition
    nodes.append(_node("out", "PressureOutlet", 1, pressure=1e5))
    edges = [_edge("e1", "in", "out", 0, 0, 0, 0.05)]
    with pytest.raises(ValueError, match="composition"):
        load_case(_dump(tmp_path, "nofeed.yaml", g, nodes, edges))


def test_reacting_without_mechanism_uses_packaged_thermo_inp(tmp_path):
    # With a species list but no mechanismFile, the bundled NASA Glenn / CEA thermo.inp is used.
    g = {"thermoModel": "equilibrium", "species": "H2, O2, N2, H2O, OH, H, O"}
    nodes = [
        _node("in", "MassFlowInlet", 0, massFlowRate=1.0, totalTemperature=300.0, composition="H2:1"),
        _node("out", "PressureOutlet", 1, pressure=1e5, composition="H2:1"),
    ]
    edges = [_edge("e1", "in", "out", 0, 0, 0, 0.05)]
    net = load_case(_dump(tmp_path, "packaged.yaml", g, nodes, edges))
    assert net.gas.species_names == ["H2", "O2", "N2", "H2O", "OH", "H", "O"]


# --------------------------------------------------------------------------- #
# 4b. automatic species slate (CEA-style) over the packaged thermo.inp
# --------------------------------------------------------------------------- #
def _auto_reacting(tmp_path, composition, name, Tinit=2500.0):
    """inlet(composition) -> EquilibriumFlame -> outlet on the auto-species reacting model."""
    g = {
        "thermoModel": "equilibrium",  # species defaults to "auto"; no mechanismFile
        "equilibriumTInit": Tinit,
        "frozenTInit": 300.0,
        "referencePressure": 101325.0,
        "referenceTemperature": 300.0,
        "referenceMassFlow": 1.0,
    }
    nodes = [
        _node(
            "in", "MassFlowInlet", 0, label="feed", massFlowRate=1.0, totalTemperature=300.0, composition=composition
        ),
        _node("flame", "EquilibriumFlame", 1, label="flame"),
        _node("out", "PressureOutlet", 2, label="out", pressure=101325.0, backflowTotalTemperature=300.0),
    ]
    edges = [_edge("e1", "in", "flame", 0, 0, 0, 0.05), _edge("e2", "flame", "out", 1, 0, 1, 0.05)]
    return _dump(tmp_path, name, g, nodes, edges)


def test_auto_slate_h2_air_runs_raw(tmp_path):
    # H/O/N admits ~30 gas species (below the reduce threshold) -> kept as-is.
    net = load_case(_auto_reacting(tmp_path, "H2:1.0, O2:0.5, N2:1.88", "auto_h2.yaml"))
    names = net.gas.species_names
    for feed in ("H2", "O2", "N2"):
        assert feed in names
    report = net.gas.species_set.reduction_report
    assert report["reducer"] == "none"
    assert report["n_candidates"] == report["n_kept"]
    net.solve()  # converges


def test_auto_slate_hydrocarbon_reduces(tmp_path):
    # CH4/air -> {C,H,O,N} admits ~115 gas species -> reduced.
    net = load_case(_auto_reacting(tmp_path, "CH4:1.0, O2:2.0, N2:7.52", "auto_ch4.yaml"))
    names = net.gas.species_names
    report = net.gas.species_set.reduction_report
    assert report["reducer"] == "equilibrium_sampling"
    assert report["n_candidates"] > 100
    assert report["n_kept"] < report["n_candidates"]  # actually trimmed
    # the feed and the major products survive
    for expect in ("CH4", "CO2", "H2O", "CO", "N2"):
        assert expect in names
    net.solve()


def test_auto_slate_liquid_fuel_feed(tmp_path):
    # A condensed feed (liquid Jet-A) is carried in the species_set but masked out of the products.
    net = load_case(_auto_reacting(tmp_path, "Jet-A(L):1.0, O2:17.75, N2:66.7", "auto_jeta.yaml"))
    lib = net.gas.species_set
    assert "Jet-A(L)" in lib.species_names
    assert not lib.product_mask[lib.species_index["Jet-A(L)"]]  # feed-only, never a product
    assert lib.product_mask[lib.species_index["CO2"]]
    net.solve()


def test_reacting_inlet_requires_composition(tmp_path):
    g = {
        "thermoModel": "equilibrium",
        "mechanismFile": MECH,
        "species": "H2, O2, N2, H2O, OH, H, O, HO2",
        "referencePressure": 101325.0,
        "referenceTemperature": 300.0,
        "referenceMassFlow": 1.0,
    }
    nodes = [
        _node("in", "MassFlowInlet", 0, label="in", massFlowRate=1.0, totalTemperature=300.0),  # no composition
        _node("out", "PressureOutlet", 1, label="out", pressure=101325.0, backflowTotalTemperature=300.0),
    ]
    edges = [_edge("e1", "in", "out", 0, 0, 0, 0.05)]
    with pytest.raises(ValueError, match="composition"):
        load_case(_dump(tmp_path, "nocomp.yaml", g, nodes, edges)).compile()


# --------------------------------------------------------------------------- #
# 5. round-trip (save -> load) of a reacting case
# --------------------------------------------------------------------------- #
def test_reacting_roundtrip_resolves(tmp_path):
    net = load_case(_series_reacting(tmp_path, name="rt_src.yaml"))
    sol = net.solve()
    out = str(tmp_path / "rt.yaml")
    save_case(net, out, solution=sol)
    doc = yaml.safe_load(open(out))
    ga = doc["model"]["globalAttributes"]
    assert ga["thermoModel"] == "equilibrium"
    assert ga["mechanismFile"] == MECH  # preserved through provenance
    # the auto edges stay 'auto' (the marker closure handles the split internally -- no need to
    # bake the frozen/equilibrium labels into the file); the marker rides in as a 'burnt' dataset
    assert [e["attributes"]["thermoModel"] for e in doc["model"]["edges"]] == ["auto", "auto"]
    chem = next(d for d in doc["data"]["datasets"] if d["name"] == "Mean flow chemistry")
    burnt = next(it for it in chem["items"] if it["name"] == "burnt")
    assert burnt["values"][0] == pytest.approx(0.0, abs=1e-6)  # fresh approach
    assert burnt["values"][1] == pytest.approx(1.0, abs=1e-6)  # burnt downstream

    net2 = load_case(out)
    assert net2._edge_models == [None, None] and net2.compile().edge_model.tolist() == [EQ_MARKER, EQ_MARKER]
    est0 = states_table(net.compile(), sol.x)
    sol2 = net2.solve()
    est1 = states_table(net2.compile(), sol2.x)
    assert sol2.converged
    assert float(est1[ES_T, 1]) == pytest.approx(float(est0[ES_T, 1]), rel=1e-6)


def _series_reacting_taper(tmp_path, name="reacting_taper.yaml"):
    """inlet(H2/air) -> TaperedDuct (a composite) -> EquilibriumFlame -> outlet, equilibrium model."""
    g = {
        "thermoModel": "equilibrium",
        "mechanismFile": MECH,
        "species": "H2, O2, N2, H2O, OH, H, O, HO2",
        "equilibriumTInit": 2500.0,
        "frozenTInit": 300.0,
        "referencePressure": 101325.0,
        "referenceTemperature": 300.0,
        "referenceMassFlow": 1.0,
    }
    nodes = [
        _node("in", "MassFlowInlet", 0, label="fuel-air", massFlowRate=1.0, totalTemperature=300.0, composition=H2_AIR),
        _node("tap", "TaperedDuct", 1, label="taper", areaProfile="0:0.05, 0.1:0.04"),
        _node("flame", "EquilibriumFlame", 2, label="flame"),
        _node(
            "out",
            "PressureOutlet",
            3,
            label="out",
            pressure=101325.0,
            backflowTotalTemperature=300.0,
            composition=H2_AIR,
        ),
    ]
    edges = [
        _edge("e1", "in", "tap", 0, 0, 0, 0.05, thermoModel="auto"),
        _edge("e2", "tap", "flame", 1, 0, 1, 0.04, thermoModel="auto"),
        _edge("e3", "flame", "out", 1, 0, 2, 0.04, thermoModel="auto"),
    ]
    return _dump(tmp_path, name, g, nodes, edges)


def test_reacting_composite_roundtrip(tmp_path):
    """A reacting case carrying a composite (TaperedDuct) survives save + reload + re-solve.

    Exercises two composite-aware serialization paths: the per-edge chemistry export
    (``stream_mass_fractions`` must flatten the composite to read feed compositions, else it
    reads ``residual_id`` off the composite and raises) and the taper's station areas (which
    must reload bit-identical to the external edge areas, or the boundary duct's equal-area
    check fails on reload).  The reload also asserts ``species`` was emitted as a YAML list."""
    net = load_case(_series_reacting_taper(tmp_path))
    sol = net.solve()
    assert sol.converged
    out = str(tmp_path / "rt_composite.yaml")
    save_case(net, out, solution=sol)  # composite chemistry export must not raise

    doc = yaml.safe_load(open(out))
    assert isinstance(doc["model"]["globalAttributes"]["species"], list)  # not a joined string

    net2 = load_case(out)
    sol2 = net2.solve()
    assert sol2.converged
    est0 = states_table(net.compile(), sol.x)
    est1 = states_table(net2.compile(), sol2.x)
    assert float(est1[ES_T, -1]) == pytest.approx(float(est0[ES_T, -1]), rel=1e-6)


def test_parse_species_list_and_string():
    """The species slate reads from a YAML list (verbatim, so comma-bearing CEA names survive)
    or a comma/whitespace string (a hand-written / UI convenience for simple names)."""
    from nefes.io.yaml_in import _parse_species

    names = ["C2H2,acetylene", "N2", "CH3CHO,ethanal"]
    assert _parse_species(names) == names  # a list keeps each name verbatim, commas and all
    assert _parse_species("H2, O2, N2") == ["H2", "O2", "N2"]  # legacy comma/space string
    assert _parse_species("auto") == ["auto"]
    assert _parse_species(None) is None


def test_reacting_residual_columns_named_z_and_marker(tmp_path):
    """A reacting network labels its residual columns ``z1, z2, ...`` for the mixture fractions
    and ``marker`` for the burnt marker, rather than the (poorly named) feed-stream labels."""
    from nefes.solver import residual_groups

    net = load_case(_series_reacting(tmp_path, name="rt_cols.yaml"))
    labels, _ids = residual_groups(net.compile())
    assert labels[:3] == ["mass", "pressure", "energy"]
    assert "marker" in labels  # the burnt marker is named, not "scalar#k"
    assert all(lab.startswith("z") for lab in labels[3:] if lab != "marker")  # mixture fractions z1..


def test_format_residuals_reports_nonphysical_edges(tmp_path):
    """A non-physical state produces a readable per-edge diagnostic, not a raw ``LinAlgError``
    from deep in the recovery -- the failed-solve report must not itself crash."""
    from nefes.solver import format_residuals

    net = load_case(_series_reacting(tmp_path, name="rt_nonphys.yaml"))
    sol = net.solve()
    x = sol.x.copy()
    x[0, :] = 1.0e9  # absurd mass flow: the KE static-state bracket fails on recovery
    text = format_residuals(net.compile(), x)
    assert "non-physical" in text and "edge" in text


# --------------------------------------------------------------------------- #
# Restoring a saved solution (load_solution): warm-start verify vs deserialize
# --------------------------------------------------------------------------- #
def _perfect_gas_series(tmp_path, name="pg_series.yaml"):
    """air inlet -> duct -> pressure outlet, perfect gas (no transported scalars)."""
    g = {
        "thermoModel": "perfect_gas",
        "gasConstant": 287.0,
        "heatCapacityRatio": 1.4,
        "referencePressure": 101325.0,
        "referenceTemperature": 300.0,
        "referenceMassFlow": 1.0,
    }
    nodes = [
        _node("in", "MassFlowInlet", 0, label="air", massFlowRate=1.0, totalTemperature=300.0),
        _node("d", "Duct", 1, label="duct", length=0.0),
        _node("out", "PressureOutlet", 2, label="out", pressure=100000.0, backflowTotalTemperature=300.0),
    ]
    edges = [_edge("e1", "in", "d", 0, 0, 0, 0.05), _edge("e2", "d", "out", 1, 0, 1, 0.05)]
    return _dump(tmp_path, name, g, nodes, edges)


def _save_solved(tmp_path, case_path, out_name):
    """Solve a case, embed the solution, and return ``(network, solution, saved_path)``."""
    net = load_case(case_path)
    sol = net.solve()
    assert sol.converged
    out = str(tmp_path / out_name)
    save_case(net, out, solution=sol)
    return net, sol, out


def test_load_solution_warm_returns_at_zero_iterations(tmp_path):
    """The default ``method="warm"`` reload verifies the stored state with a single kappa=0 stage.

    A faithfully-saved solution is already below tolerance, so the stage's convergence check
    returns at iteration 0 -- no Jacobian assembled -- and the recovered state matches the
    original to full precision (the YAML round-trips floats exactly)."""
    import numpy as np

    from nefes.io import load_solution

    _net, sol, out = _save_solved(tmp_path, _series_reacting(tmp_path, name="warm.yaml"), "warm_solved.yaml")
    restored = load_solution(out)  # method="warm" is the default
    assert restored.converged
    assert restored.iterations == 0  # converged on the initial residual, no Newton step
    assert restored.residual_norm < 1e-9
    np.testing.assert_allclose(restored.x, sol.x, rtol=0, atol=1e-12)


def test_load_solution_deserialize_returns_stored_state(tmp_path):
    """``method="deserialize"`` returns the stored state verbatim, with no solve.

    The state is bit-identical to what was saved and ``residual_norm`` is ``NaN`` (never
    evaluated), flagging that the reload trusted the file rather than verifying it."""
    import math

    import numpy as np

    from nefes.io import load_solution

    _net, sol, out = _save_solved(tmp_path, _series_reacting(tmp_path, name="des.yaml"), "des_solved.yaml")
    restored = load_solution(out, method="deserialize")
    assert restored.iterations == 0
    assert math.isnan(restored.residual_norm)  # not evaluated -- the file is trusted
    assert np.array_equal(restored.x, sol.x)  # exact, not merely close


def test_load_solution_with_composite_reads_the_state_beside_the_drawn_series(tmp_path):
    """A composite's two views of the same solve, and that the reload takes the whole one.

    A composite expands into internal edges the solver state carries but no drawn element maps
    to.  The series under ``data`` stop at the drawn ones, because that is what the UI binds
    them to; the state over every edge travels in ``solverState`` beside them.  A warm reload
    landing at iteration 0 is what says the second was read: a state missing its internal edges
    would need a Newton step.
    """
    import numpy as np

    from nefes.io import load_solution

    net, sol, out = _save_solved(tmp_path, _series_reacting_taper(tmp_path, name="comp.yaml"), "comp_solved.yaml")
    prob = net.compile()
    assert prob.n_edges > len(net._edges)  # the taper added internal edges

    doc = yaml.safe_load(open(out))
    for ds in doc["data"]["datasets"]:
        for item in ds["items"]:
            if item["target"] == "edge":
                assert len(item["values"]) == len(net._edges), f"{ds['name']} / {item['name']}"

    state = doc["solverState"]["states"][0]
    assert state["edges"] == prob.n_edges
    assert len(state["values"]) == prob.n_solve

    restored = load_solution(out)
    assert restored.converged and restored.iterations == 0
    np.testing.assert_allclose(restored.x, sol.x, rtol=0, atol=1e-12)


def test_a_composite_case_stripped_of_its_solver_state_says_so(tmp_path):
    """What a UI re-save leaves behind, and that reloading it does not pretend otherwise."""
    from nefes.io import load_solution

    _net, _sol, out = _save_solved(tmp_path, _series_reacting_taper(tmp_path, name="strip.yaml"), "strip_solved.yaml")
    doc = yaml.safe_load(open(out))
    doc.pop("solverState")  # exactly what a case round-tripped through the UI comes back as
    with open(out, "w") as fh:
        yaml.safe_dump(doc, fh)

    with pytest.raises(ValueError, match="no 'solverState' section"):
        load_solution(out)


def test_load_solution_perfect_gas_no_chemistry(tmp_path):
    """A perfect gas carries no scalars (``n_solve == 3``), so the reload needs no chemistry
    dataset: only mdot/p/h_t are restored and the warm verify still lands at iteration 0."""
    import numpy as np

    from nefes.io import load_solution

    _net, sol, out = _save_solved(tmp_path, _perfect_gas_series(tmp_path), "pg_solved.yaml")
    restored = load_solution(out, method="deserialize")
    assert np.array_equal(restored.x, sol.x)
    restored_warm = load_solution(out)
    assert restored_warm.converged and restored_warm.iterations == 0


def test_solution_from_yaml_delegates(tmp_path):
    """``Solution.from_yaml`` is the method form of :func:`load_solution` and honors the toggle."""
    import numpy as np

    from nefes import Solution

    _net, sol, out = _save_solved(tmp_path, _series_reacting(tmp_path, name="fromyaml.yaml"), "fromyaml_solved.yaml")
    restored = Solution.from_yaml(out, method="deserialize")
    assert np.array_equal(restored.x, sol.x)


def test_load_solution_without_saved_solution_raises(tmp_path):
    """Restoring a case that carries no solution reports the missing dataset clearly."""
    from nefes.io import load_solution

    net = load_case(_series_reacting(tmp_path, name="nosol.yaml"))
    out = str(tmp_path / "nosol_out.yaml")
    net.to_yaml(out)  # topology only, no solution embedded
    with pytest.raises(ValueError, match="no saved dataset named 'Mean flow'"):
        load_solution(out)


def test_load_solution_deserialize_rejects_solve_kwargs(tmp_path):
    """``method="deserialize"`` does not solve, so forwarding solve kwargs is an error."""
    from nefes.io import load_solution

    _net, _sol, out = _save_solved(tmp_path, _series_reacting(tmp_path, name="deskw.yaml"), "deskw_solved.yaml")
    with pytest.raises(TypeError, match="does not solve"):
        load_solution(out, method="deserialize", tol=1e-8)


def test_load_solution_unknown_method_raises(tmp_path):
    """An unrecognized ``method`` names both valid choices in the error."""
    from nefes.io import load_solution

    _net, _sol, out = _save_solved(tmp_path, _series_reacting(tmp_path, name="badm.yaml"), "badm_solved.yaml")
    with pytest.raises(ValueError, match="unknown method 'bogus'"):
        load_solution(out, method="bogus")


def test_load_solution_edge_count_mismatch_raises(tmp_path):
    """A saved series whose length disagrees with the network's edge count is rejected (the file
    was saved for a different network), rather than silently reshaped."""
    from nefes.io import load_solution

    _net, _sol, out = _save_solved(tmp_path, _series_reacting(tmp_path, name="mism.yaml"), "mism_solved.yaml")
    doc = yaml.safe_load(open(out))
    mean = next(ds for ds in doc["data"]["datasets"] if ds["name"] == "Mean flow")
    mean["items"][0]["values"].append(0.0)  # one extra edge value than the network has
    bad = str(tmp_path / "mism_bad.yaml")
    open(bad, "w").write(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="different network"):
        load_solution(bad)


def _two_node_case(tmp_path, name, edge):
    """A minimal inlet -> outlet case carrying the given (possibly malformed) edge."""
    g = {"gasConstant": 287.0, "heatCapacityRatio": 1.4, "referencePressure": 101325.0, "referenceTemperature": 300.0}
    nodes = [
        _node("TotalPressureInlet_1", "TotalPressureInlet", 0, label="in", totalPressure=2e5, totalTemperature=300.0),
        _node("PressureOutlet_1", "PressureOutlet", 1, label="out", pressure=1.5e5, backflowTotalTemperature=300.0),
    ]
    return _dump(tmp_path, name, g, nodes, [edge])


def test_edge_handle_naming_wrong_node_is_rejected(tmp_path):
    """A targetHandle that names a node other than the edge's own target is rejected on load.

    Nemo binds a flow edge to the port its handle names; a handle pointing at a different (or
    absent) node leaves the edge unbound, so Nemo drops it silently.  The loader must reject such
    a file loudly rather than admit a phantom edge whose endpoint does not exist.
    """
    edge = _edge("edge_1", "TotalPressureInlet_1", "PressureOutlet_1", 0, 0, 0, 0.02)
    edge["targetHandle"] = "SomeOtherNode-port-0"  # names a node that is not this edge's target
    path = _two_node_case(tmp_path, "bad_handle.yaml", edge)
    with pytest.raises(ValueError, match="does not name its target node"):
        load_case(path)


def test_edge_handle_without_port_ordinal_is_rejected(tmp_path):
    """A handle carrying no ``-port-<k>`` ordinal is rejected with a pointed message."""
    edge = _edge("edge_1", "TotalPressureInlet_1", "PressureOutlet_1", 0, 0, 0, 0.02)
    edge["sourceHandle"] = "TotalPressureInlet_1"  # no port ordinal at all
    path = _two_node_case(tmp_path, "no_port.yaml", edge)
    with pytest.raises(ValueError, match="cannot parse a port ordinal"):
        load_case(path)
