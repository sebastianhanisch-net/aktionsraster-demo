"""Aussagen der README zum Vergleich mit linearen Regeln, zu den zwei Wagen und zum Raster-Entwurf."""

from pathlib import Path

import numpy as np
import pytest

import akr_constants as C
import akr_evaluation as ev
import akr_q as q
import akr_welt as w

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def _zeile(anfang):
    for zeile in README.splitlines():
        if zeile.startswith("| " + anfang + " |"):
            return [z.strip() for z in zeile.strip("|").split("|")][1:]
    raise AssertionError(f"Zeile {anfang!r} fehlt in der README")


def _zwei_wagen_zeile(nz, na):
    """Die Zeile der Zwei-Wagen-Tabelle (der Anfang „7, 9“ kommt auch in der Lernlücken-Tabelle vor, deshalb erst ab deren Überschrift)."""
    teil = README.split("### Zwei Stellgrößen")[1].split("###")[0]
    for zeile in teil.splitlines():
        if zeile.startswith(f"| {nz}, {na} |"):
            return [z.strip() for z in zeile.strip("|").split("|")][1:]
    raise AssertionError(f"Zeile {nz}, {na} fehlt")


def median(werte):
    return ev.v.kennzahlen(ev.feld(werte))["median"]


def weg(werte):
    return int(np.sum(~np.isfinite(werte)))


def test_lineare_regeln():
    assert ev.komma(ev.linear_median("reinforce"), 3) == "1,003" and ev.komma(ev.linear_median("kritiker"), 3) == "1,000"
    assert "REINFORCE im Median 1,003, mit einem Kritiker 1,000" in README


def test_32_laeufe_bei_5_zellen_5_stufen():
    h = ev.haupt_werte(5, 5, 200_000)
    assert len(h) == 32 and weg(h) == 12 and weg(h[:8]) == 0 and ev.jtext(median(h)) == "8,82"
    assert np.array_equal(h[:8], ev.feld(ev.daten()["lang"]["200000"][0]))
    assert "12 weg (Median 8,82)" in README


def test_startregel_der_linearen_verfahren():
    assert ev.jtext(ev.linear_start()) == "1,44" and "0,6-Fachen der besten Regel (J/J* 1,44)" in README


@pytest.mark.parametrize("zelle", [f"{nz},{na}" for nz, na in C.DOPPEL_ZELLEN])
def test_tabelle_der_zwei_wagen(zelle):
    nz, na = (int(x) for x in zelle.split(","))
    a, b = ev.doppel(zelle, C.DOPPEL_MARKEN[0]), ev.doppel(zelle, C.DOPPEL_MARKEN[1])
    zellen = _zwei_wagen_zeile(nz, na)
    assert zellen[0] == f"{ev.ganz(a['groesse_gemeinsam'])} / {ev.ganz(a['groesse_getrennt'])}"
    assert zellen[1] == f"{weg(a['gemeinsam'])} / {weg(b['gemeinsam'])}"
    assert zellen[2] == f"{weg(a['getrennt'])} / {weg(b['getrennt'])}"
    assert a["groesse_gemeinsam"] == nz ** 4 * na ** 2 and a["groesse_getrennt"] == 2 * nz ** 2 * na


def test_gemeinsame_tabelle_immer_instabil_getrennt_bei_7_zellen_wie_ein_wagen():
    assert all(weg(ev.doppel(z, m)["gemeinsam"]) == 8 for z in ("3,3", "3,5", "5,3", "5,5", "7,5", "7,7") for m in C.DOPPEL_MARKEN)
    d5, d7 = ev.doppel("7,5", 1_000_000), ev.doppel("7,7", 1_000_000)
    werte = [median(d["getrennt"]) for d in (d5, d7)] + [median(d["ein_wagen"]) for d in (d5, d7)]
    assert [ev.jtext(x) for x in werte] == ["5,04", "3,50", "5,05", "3,50"]


def test_zusammengesetzte_regel_liegt_in_der_gemeinsamen_tabelle():
    """Eine aus zwei Einzelregeln gebaute Regel hängt nur von den zwei Zellen ab, die die gemeinsame Tabelle ohnehin unterscheidet."""
    n_z, n_a = 7, 5
    R = q.Raster(w.doppelwagen(), [dict(n_z=n_z, n_a=n_a)])
    kombi = q.kombiniere(np.arange(n_z ** 2) % n_a, (np.arange(n_z ** 2) // 7) % n_a, n_z, n_a)
    assert len(kombi) == int(R.S[0]) and 0 <= kombi.min() and kombi.max() < n_a ** 2


def test_entwurf_zaehlung():
    k20, k50 = ev.entwurf_zaehlung(20_000), ev.entwurf_zaehlung(50_000)
    for zeile, z in ((_zeile("beste Zahl bei 20 000"), k20), (_zeile("beste Zahl bei 50 000"), k50)):
        assert [int(x) for x in zeile] == [z.get(na, 0) for na in C.N_A] + [z.get(None, 0)]
        assert sum(int(x) for x in zeile) == 27


def test_entwurf_eine_groesse_geaendert():
    varianten = [(2.0, 1.5, 0.2), (1.0, 1.5, 0.2), (4.0, 1.5, 0.2), (2.0, 1.0, 0.2), (2.0, 3.0, 0.2), (2.0, 1.5, 0.05), (2.0, 1.5, 0.5)]
    assert [ev.beste_stufenzahl(ev.entwurf_reihe(*x, 20_000)) for x in varianten] == [9] * 7
    assert [ev.beste_stufenzahl(ev.entwurf_reihe(*x, 50_000)) for x in varianten] == [15, 15, 15, 15, 15, 31, 15]


def test_entwurf_weit_vom_optimum():
    weit = [(A, L, s) for A in C.ENTWURF_A for L in C.ENTWURF_L for s in C.ENTWURF_S
            if not min(z["median"] for z in ev.entwurf_reihe(A, L, s, 50_000)) <= C.ENTWURF_UNBRAUCHBAR]
    assert len(weit) == 16 and [sum(s == x for _, _, s in weit) for x in C.ENTWURF_S] == [9, 1, 6]
    assert "16 der 27 Entwürfe" in README


def test_bereich_a_eins_besser_als_zwei():
    a1 = ev.entwurf_reihe(1.0, 1.5, 0.2, 50_000)[C.N_A.index(15)]["median"]
    a2 = ev.entwurf_reihe(2.0, 1.5, 0.2, 50_000)[C.N_A.index(15)]["median"]
    assert ev.jtext(a1) == "1,45" and ev.jtext(a2) == "1,60" and "1,45 statt 1,60" in README


def test_entwurf_gleichauf_mit_9_stufen():
    for x in ((1.0, 1.5, 0.2), (2.0, 1.5, 0.5)):
        med = {z["na"]: z["median"] for z in ev.entwurf_reihe(*x, 50_000)}
        assert med[15] < med[9] <= C.NAH * med[15]


def test_bei_grosser_stoerung_ist_a_eins_instabil():
    for L in C.ENTWURF_L:
        for marke in C.ENTWURF_MARKEN:
            assert all(z["median"] == float("inf") for z in ev.entwurf_reihe(1.0, L, 0.5, marke))


def test_bei_kleiner_stoerung_sinken_die_kosten_der_tabelle_weniger():
    j_klein, j_normal = (q.j_stern_sim(w.wagen(s=s)) for s in (0.05, 0.2))
    for A in C.ENTWURF_A:
        for L in C.ENTWURF_L:
            klein, normal = (min(z["median"] for z in ev.entwurf_reihe(A, L, s, 50_000)) for s in (0.05, 0.2))
            assert normal * j_normal / (klein * j_klein) < 0.6 * j_normal / j_klein


def test_beste_kosten_bei_kleiner_stoerung_sind_klein():
    klein, normal = (q.j_stern_sim(w.wagen(s=s)) for s in (0.05, 0.2))
    assert klein == pytest.approx(normal / 16, rel=0.05)
