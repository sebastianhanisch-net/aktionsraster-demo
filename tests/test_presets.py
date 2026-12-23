"""Presets: Werte erlaubt, erstes Preset = Standard, und je Preset die erwarteten Verdikt-Zeilen (Anfang des Textes)."""

import pytest

import akr_constants as C
import akr_evaluation as ev
import akr_presets as P

# je Preset: (Lernen, Stufenzahl, Zwei Stellgrößen, Entwurf); None = hier nichts Neues gegenüber dem Standard
ERWARTET = {
    "Wenig Daten: 9 Stufen": ("**Raster zu grob:**", "**Optimum innen:**", "**Gemeinsame Tabelle instabil:**", "**Grundfall:**"),
    "Zu viele Stufen für die Daten": ("**Noch weit von der Rasterregel:**", "**Optimum innen:**", None, None),
    "Grobes Raster": ("**Raster zu grob:**", "**Feinste vorn (Rand):**", None, None),
    "Viel Daten: feine Stufen": ("**Trägt auf diesem Raster:**", "**Feinste vorn (Rand):**", None, None),
    "Zwei Stellgrößen": (None, None, "**Gemeinsame Tabelle instabil:**", None),
}


def _wert(name, key):
    return C.PRESETS[name].get(key, P.SETTING_SPECS[P.PRESET_KEYS[key]].default)


def test_jedes_preset_hat_hilfe_und_nur_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP) == set(ERWARTET)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_sind_erlaubt():
    for name in C.PRESETS:
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert P.begrenze(spec, _wert(name, key)) == _wert(name, key), (name, key)


def test_erstes_preset_ist_der_standard():
    name = next(iter(C.PRESETS))
    assert all(_wert(name, key) == P.SETTING_SPECS[sk].default for key, sk in P.PRESET_KEYS.items())


def test_presets_sind_verschieden_und_setzen_jeder_seinen_schluessel():
    voll = [tuple(_wert(n, k) for k in P.PRESET_KEYS) for n in C.PRESETS]
    assert len(set(voll)) == len(voll)
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def _verdikte(name):
    w = lambda k: _wert(name, k)
    r = ev.lauf(w("nz"), w("na"), w("schritte"), w("seed"))
    lernen = ev.verdict_lernen(r["j"], r["raster"])[1]
    stufen = ev.verdict_stufenzahl([z["median"] for z in ev.haupt_reihe(w("nz2"), w("schritte2"))])[1]
    dop = ev.doppel(w("zelle"), w("schritte3"))
    zwei = ev.verdict_zwei(w("modus"), dop["gemeinsam"], dop["getrennt"], dop["ein_wagen"])[1]
    e = [z["median"] for z in ev.entwurf_reihe(w("a"), w("l"), w("s"), 50_000)]
    basis = [z["median"] for z in ev.entwurf_reihe(C.A_STUFEN, C.L_RASTER, C.STOERUNG, 50_000)]
    entwurf = ev.verdict_entwurf(e, basis, (w("a"), w("l"), w("s")) == (C.A_STUFEN, C.L_RASTER, C.STOERUNG))[1]
    return lernen, stufen, zwei, entwurf


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_die_erwarteten_verdikte(name):
    for text, anfang in zip(_verdikte(name), ERWARTET[name]):
        if anfang is not None:
            assert text.startswith(anfang), (name, text)
