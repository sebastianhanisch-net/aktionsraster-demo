"""Randfälle: Grenzen der Regler, Klemmen am Rasterrand, unbesuchte Zellen, Adresszeile."""

import numpy as np
import pytest

import akr_constants as C
import akr_evaluation as ev
import akr_presets as P
import akr_q as q
import akr_welt as w


def test_marken_bis():
    assert ev.marken_bis(1000) == [200, 1000]
    assert ev.marken_bis(20_000) == [200, 1000, 5000, 10000, 20000]
    assert ev.marken_bis(50_000) == list(C.ZWISCHENSTAENDE)


def test_zustand_klemmt_am_rand():
    R = q.Raster(w.wagen(), [dict(n_z=5, n_a=3)])
    x = np.array([[-99.0, -99.0], [99.0, 99.0], [1.5, -1.5], [0.0, 0.0]])
    assert R.zustand(x, np.zeros(4, dtype=np.int64)).tolist() == [0, 24, 4, 12]


def test_unbesuchte_zellen_nehmen_die_kleinste_beschleunigung():
    Q = np.array([[0.0, 0.0, 0.0], [5.0, 1.0, 2.0], [0.0, 3.0, 4.0]])
    N = np.array([[0, 0, 0], [1, 1, 1], [0, 2, 0]])
    assert q.regel_aus(Q, N).tolist() == [0, 1, 1]          # erste Zelle nie besucht: Stufe 0 (u = 0); dritte: nur Stufe 1 zählt
    assert q.stufen(3, 2.0)[0] == 0.0
    feld = ev.regelfeld(3, 3, np.zeros(9, dtype=int), np.arange(9) > 0)
    assert np.isnan(feld[0, 0]) and feld[1, 1] == 0.0


@pytest.mark.parametrize("nz,na,schritte", [(5, 3, 1000), (21, 31, 1000)])
def test_lauf_an_den_grenzen_der_regler(nz, na, schritte):
    r = ev.lauf(nz, na, schritte, C.SEED_MAX)
    assert [s["schritte"] for s in r["stände"]] == [200, 1000]
    assert r["stände"][-1]["feld"].shape == (nz, nz) and 0 < r["besucht"] <= 1 and r["eintraege"] == nz * nz * na
    assert r["j"] > 0 or not np.isfinite(r["j"])


def test_besuche_wachsen_mit_den_schritten():
    r = ev.lauf(9, 9, 10_000, 3)
    anteile = [s["besucht"] for s in r["stände"]]
    assert anteile == sorted(anteile) and anteile[-1] > anteile[0]


@pytest.mark.parametrize("state_key,roh,erwartet", [
    ("nz_wahl", "12", 13), ("nz_wahl", "1000", 21), ("na_wahl", "-4", 3), ("schritte_wahl", "30000", 20_000), ("seed_input", "-5", 0),
    ("seed_input", "10000000", C.SEED_MAX), ("zelle_wahl", "7,5", "7,5"), ("zelle_wahl", "4,4", None), ("modus_wahl", "beides", None),
    ("nz_wahl", "abc", None), ("a_wahl", "nan", None), ("a_wahl", "3.4", 4.0), ("s_wahl", "0", 0.05),
])
def test_adresszeile_wird_begrenzt(state_key, roh, erwartet):
    assert P.begrenze(P.SETTING_SPECS[state_key], roh) == erwartet


def test_alle_standardwerte_sind_erlaubt():
    for key, spec in P.SETTING_SPECS.items():
        assert spec.optionen is None or spec.default in spec.optionen, key
