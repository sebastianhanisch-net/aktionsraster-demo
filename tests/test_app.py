"""AppTest über Streamlit: Start, jeder Knopf, jeder Regler an beiden Enden, Adresszeile, PDF."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import akr_constants as C
import akr_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app(query=None) -> AppTest:
    at = AppTest.from_file(APP_PATH)
    for k, v in (query or {}).items():
        at.query_params[k] = v
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_startet_mit_den_erwarteten_abschnitten():
    at = _fresh_app()
    ueberschriften = [s.value for s in at.subheader]
    assert ueberschriften == ["🔬 Was lernt die Tabelle?", "🔬 Wandert die beste Stufenzahl?", "🔬 Zwei Stellgrößen", "🔬 Hängt es am Raster-Entwurf?",
                              "🚧 Wo die Annahmen enden"]
    assert len(at.metric) == 6


def test_jeder_knopf_laeuft():
    anzahl = len(_fresh_app().button)
    assert anzahl >= len(C.PRESETS) + 2
    for index in range(anzahl):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (at.button[index].label, [str(e) for e in at.exception])


def test_pdf_nur_auf_klick():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run(timeout=TIMEOUT)
    assert not at.exception and len(at.get("download_button")) == 1
    at.sidebar.select_slider(key="nz_wahl").set_value(9).run(timeout=TIMEOUT)
    assert not at.get("download_button")          # nach einer Änderung gehört das alte PDF nicht mehr zur Anzeige


@pytest.mark.parametrize("ende", ["lo", "hi"])
def test_alle_regler_zugleich_an_einem_ende(ende):
    """Alle Regler zugleich am unteren bzw. oberen Ende (einzeln verstellt sie test_layout.py)."""
    spec_wert = {s.url_param: str(getattr(s, ende)) for s in P.SETTING_SPECS.values()}
    at = _fresh_app(spec_wert)
    for state_key, spec in P.SETTING_SPECS.items():
        for art in ("select_slider", "selectbox", "radio", "number_input"):
            try:
                regler = getattr(at.sidebar, art)(key=state_key)
                break
            except KeyError:
                continue
        assert regler.value == getattr(spec, ende), state_key


def test_regler_extreme_gemeinsam():
    at = _fresh_app({"nz": "21", "na": "31", "t": "50000", "nz2": "21", "t2": "10000", "zelle": "7,7", "t3": "1000000", "modus": "getrennt",
                     "a": "4", "l": "3", "s": "0.5", "seed": "999999"})
    assert at.sidebar.select_slider(key="nz_wahl").value == 21 and at.sidebar.radio(key="modus_wahl").value == "getrennt"
    assert at.sidebar.number_input(key="seed_input").value == C.SEED_MAX


def test_adresszeile_mit_unsinn_bleibt_beim_standard():
    at = _fresh_app({"nz": "xyz", "zelle": "1,1", "seed": "1e9"})
    assert at.sidebar.select_slider(key="nz_wahl").value == C.DEFAULT_N_Z
    assert at.sidebar.selectbox(key="zelle_wahl").value == P.SETTING_SPECS["zelle_wahl"].default
    assert at.sidebar.number_input(key="seed_input").value == C.DEFAULT_SEED


def test_stand_der_tabelle_laesst_sich_zurueckdrehen():
    at = _fresh_app()
    at.select_slider(key=f"stand_{C.DEFAULT_SCHRITTE}").set_value(200).run(timeout=TIMEOUT)
    assert not at.exception
    assert any("nach 200 Schritten" in m.value for m in at.markdown)


def test_ein_neuer_seed_aendert_das_ergebnis():
    at = _fresh_app()
    vorher = at.metric[0].value
    at.sidebar.number_input(key="seed_input").set_value(2).run(timeout=TIMEOUT)
    assert not at.exception and at.metric[0].value != vorher
