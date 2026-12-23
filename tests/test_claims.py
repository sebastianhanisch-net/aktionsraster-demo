"""Jede Zahl der README (und die Zählungen der App) aus `akr_daten.json` nachgerechnet; ein Ausschnitt wird mit dem Code neu gerechnet."""

import re
from pathlib import Path

import numpy as np
import pytest

import akr_bestgitter as bg
import akr_constants as C
import akr_evaluation as ev
import akr_q as q
import akr_verfahren as v
import akr_welt as w

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
INF = float("inf")


def median(werte):
    return ev.v.kennzahlen(ev.feld(werte))["median"]


def haupt(nz, na, marke):
    return median(ev.haupt_werte(nz, na, marke))


def _zeile(text_anfang):
    """Die README-Tabellenzeile, die mit `text_anfang` beginnt, als Liste ihrer Zellen (ohne Fettdruck)."""
    for zeile in README.splitlines():
        if zeile.startswith("| " + text_anfang + " |"):
            return [z.strip().replace("**", "") for z in zeile.strip("|").split("|")][1:]
    raise AssertionError(f"Zeile {text_anfang!r} fehlt in der README")


# ------------------------------------------------------------------ Die Daten gehören zum Code

def test_abstimmung_waehlt_die_benutzte_einstellung():
    a = ev.daten()["abstimmung"]["gewaehlt"]
    assert (a["eps"], a["omega"], a["gamma"]) == (C.EPS, C.OMEGA, C.GAMMA)
    assert len(C.ABSTIMM_GITTER["eps"]) * len(C.ABSTIMM_GITTER["omega"]) * len(C.ABSTIMM_GITTER["gamma"]) == 27
    assert C.OMEGA == max(C.ABSTIMM_GITTER["omega"])          # Rand des Gitters, so steht es in der README


def test_ausschnitt_der_hauptreihe_neu_gerechnet():
    st = w.wagen()
    R, erg = q.lerne(st, [dict(n_z=13, n_a=9, lauf=l) for l in range(4)], [10_000, 20_000], C.SEED_MESSEN)
    j_stern = q.j_stern_sim(st)
    assert j_stern == pytest.approx(ev.daten()["haupt"]["j_stern"], rel=1e-5)
    for marke in (10_000, 20_000):
        J, weg = q.bewerte(R, q.regel_aus(*erg[marke]), st)
        neu = q.verhaeltnis(J, weg, j_stern)
        datei = ev.haupt_werte(13, 9, marke)[:4]
        assert neu[np.isfinite(neu)] == pytest.approx(datei[np.isfinite(datei)], rel=1e-3)
        assert np.isfinite(neu).tolist() == np.isfinite(datei).tolist()


def test_ausschnitt_der_rasterregel_neu_gerechnet():
    st = w.wagen()
    pol, _ = bg.beste_regel(st, 5, 5, A=C.A_STUFEN, L=C.L_RASTER, G=bg.Gitter(st))
    J, weg = q.bewerte(q.Raster(st, [dict(n_z=5, n_a=5)]), pol, st)
    assert float(q.verhaeltnis(J, weg, q.j_stern_sim(st))[0]) == pytest.approx(ev.raster_j(5, 5), rel=0.03)


def test_ausschnitt_der_linearen_regeln_neu_gerechnet():
    st = w.wagen()
    K0 = C.LINEAR_START * w.riccati(st)[1]
    for name, fn in (("reinforce", v.reinforce), ("kritiker", v.kritiker_regel)):
        K = fn(st, K0, [16_000], np.arange(4), C.SEED_MESSEN, **C.LINEAR[name][16_000])[16_000]
        assert v.kosten_verhaeltnis(st, K) == pytest.approx(ev.feld(ev.daten()["linear"][name]["16000"])[:4], rel=1e-3)


def test_ausschnitt_der_zwei_wagen_neu_gerechnet():
    """Die Einzelregeln hinter den „zwei getrennten Tabellen“ (7 Zellen, 5 Stufen, 200 000 Schritte, zwei der 16 Läufe)."""
    st = w.wagen()
    R, erg = q.lerne(st, [dict(n_z=7, n_a=5, lauf=l) for l in range(2)], [C.DOPPEL_MARKEN[0]], C.SEED_MESSEN)
    J, weg = q.bewerte(R, q.regel_aus(*erg[C.DOPPEL_MARKEN[0]]), st)
    neu = q.verhaeltnis(J, weg, q.j_stern_sim(st))
    datei = ev.doppel("7,5", C.DOPPEL_MARKEN[0])["ein_wagen"][:2]
    assert np.isfinite(neu).all() and neu == pytest.approx(datei, rel=1e-3)


def test_ausschnitt_des_raster_entwurfs_neu_gerechnet():
    """Ein Entwurf (A = 1, L = 3, s = 0,05), 20 000 Schritte, je Stufenzahl der erste Lauf."""
    st = w.wagen(s=0.05)
    R, erg = q.lerne(st, [dict(n_z=C.ENTWURF_N_Z, n_a=na, A=1.0, L=3.0, lauf=0) for na in C.N_A], [20_000], C.SEED_MESSEN)
    J, weg = q.bewerte(R, q.regel_aus(*erg[20_000]), st)
    neu = q.verhaeltnis(J, weg, q.j_stern_sim(st))
    datei = ev.feld(ev.daten()["entwurf"]["1,3,0.05"]["20000"])[:, 0]
    assert np.isfinite(neu).tolist() == np.isfinite(datei).tolist()
    assert neu[np.isfinite(neu)] == pytest.approx(datei[np.isfinite(datei)], rel=1e-3)


# ------------------------------------------------------------------ README: Stufenzahl

@pytest.mark.parametrize("marke", [10_000, 20_000, 50_000, 200_000])
def test_readme_tabelle_13_zellen(marke):
    zellen = _zeile(f"{marke:,}".replace(",", " "))
    assert zellen == [ev.jtext(haupt(13, na, marke)) for na in C.N_A]


def test_readme_zaehlung_der_lagen():
    assert ev.stufenzahl_lage() == {"innen": 9, "fein": 10, "grob": 0, "instabil": 1}
    assert [(nz, m) for nz in C.N_Z for m in C.MARKEN if ev.beste_stufenzahl(ev.haupt_reihe(nz, m)) is None] == [(21, 10_000)]
    assert "liegt die beste Stufenzahl 9-mal mitten im Bereich, 10-mal bei 31 und 1-mal (21 Zellen, 10 000 Schritte) ist jede instabil" in README


def test_readme_200000_schritte_feinste_vorn():
    assert all(ev.beste_stufenzahl(ev.haupt_reihe(nz, 200_000)) == 31 for nz in C.N_Z)
    nah = [nz for nz in C.N_Z if haupt(nz, 15, 200_000) <= 1.05 * haupt(nz, 31, 200_000)]
    assert nah == [7, 21]


def test_readme_beste_zahl_bei_20000_schritten():
    assert [ev.beste_stufenzahl(ev.haupt_reihe(nz, 20_000)) for nz in C.N_Z] == [31, 31, 15, 9, 5]


def test_readme_drei_stufen_immer_instabil():
    assert all(haupt(nz, 3, m) == INF for nz in C.N_Z for m in C.MARKEN)


def test_readme_besuchte_eintraege():
    besucht = ev.daten()["haupt"]["besucht"]["20000"][C.N_Z.index(13)][C.N_A.index(15)]
    assert round(100 * besucht) == 98
    assert 13 ** 2 * 15 == 2535 and 13 ** 2 * 9 == 1521 and round(20_000 / 2535) == 8 and round(20_000 / 1521) == 13


def test_readme_bei_10000_schritten_nicht_immer_die_feinste():
    assert [ev.beste_stufenzahl(ev.haupt_reihe(nz, 10_000)) for nz in (5, 7)] == [15, 15]


def test_readme_grosse_tabelle_bleibt_leer():
    besucht = ev.daten()["haupt"]["besucht"]["20000"][C.N_Z.index(21)][C.N_A.index(31)]
    assert round(100 * besucht) == 45 and "45 % besucht" in README
    assert 1.9 < haupt(13, 15, 20_000) / haupt(13, 9, 20_000) < 2.3


# ------------------------------------------------------------------ README: Rasterregel und Lernlücke

def test_readme_einzelne_zellen_lassen_sich_noch_verbessern():
    """Raster 5 Zellen, 9 Stufen: jede Regel, die sich von der besten gefundenen in genau einer Zelle unterscheidet."""
    st = w.wagen()
    pol = ev.raster_regel(5, 9)
    regeln = [pol]
    for z in range(25):
        for a in range(9):
            if a != pol[z]:
                neu = pol.copy()
                neu[z] = a
                regeln.append(neu)
    R = q.Raster(st, [dict(n_z=5, n_a=9)] * len(regeln))
    J, weg = q.bewerte(R, np.concatenate(regeln), st)
    r = q.verhaeltnis(J, weg, q.j_stern_sim(st))
    assert 0.005 < 1 - r.min() / r[0] < 0.02 and "um rund 1 % verbessern" in README

@pytest.mark.parametrize("nz", [5, 9, 13, 21])
def test_readme_tabelle_der_rasterregel(nz):
    assert _zeile(str(nz)) == [ev.jtext(ev.raster_j(nz, na)) for na in C.N_A]


def test_readme_tabelle_der_lernluecke():
    zeilen = {f"{z['nz']}, {z['na']}": z for z in ev.lernluecke()}
    assert set(zeilen) == {"5, 5", "7, 9", "9, 15"}
    for name, z in zeilen.items():
        zellen = _zeile(name)
        assert zellen[0] == ev.jtext(z["raster"])
        for zelle, marke in zip(zellen[1:], C.LANG_MARKEN):
            assert zelle.split(" (")[0] == ev.jtext(z[marke])
            weg = int(np.sum(~np.isfinite(ev.feld(ev.daten()["lang"][str(marke)][list(zeilen).index(name)]))))
            assert (f"({weg} von 8 instabil)" in zelle) == (weg > 0)
        assert z[C.LANG_MARKEN[1]] > z["raster"]          # auch nach 1 000 000 Schritten nicht eingeholt


# Die Aussagen zum Vergleich, zu den zwei Wagen und zum Raster-Entwurf stehen in test_claims_rest.py.


def test_readme_hat_keine_platzhalter():
    assert not re.findall(r"\{\{[A-Z0-9_]+\}\}|TODO", README)
