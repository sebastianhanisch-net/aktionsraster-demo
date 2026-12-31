"""Verdikte: jeder Zweig mit von Hand gewählten Zahlen."""

import numpy as np
import pytest

import akr_constants as C
import akr_evaluation as ev

INF = float("inf")


@pytest.mark.parametrize("gelernt,raster,art,anfang", [
    (INF, 2.0, "error", "**Instabil:**"),
    (3.0, 1.6, "warning", "**Raster zu grob:**"),
    (3.0, INF, "warning", "**Raster zu grob:**"),
    (1.9, 1.4, "warning", "**Noch weit von der Rasterregel:**"),
    (1.6, 1.4, "success", "**Trägt auf diesem Raster:**"),
    (1.75, 1.4, "success", "**Trägt auf diesem Raster:**"),           # genau 25 % ist noch kein „noch weit“
    (1.7501, 1.4, "warning", "**Noch weit von der Rasterregel:**"),
    (1.2, 1.5, "success", "**Trägt auf diesem Raster:**"),            # Schwelle 1,5 gilt erst darüber
])
def test_verdikt_lernen(gelernt, raster, art, anfang):
    a, text = ev.verdict_lernen(gelernt, raster)
    assert a == art and text.startswith(anfang)


@pytest.mark.parametrize("mediane,art,anfang", [
    ([INF] * 5, "error", "**Alles instabil:**"),
    ([4.0, 2.0, 1.95, 3.0, 9.0], "info", "**Nachbarn gleich:**"),
    ([9.0, 5.0, 3.0, 2.0, 1.5], "info", "**Feinste vorn (Rand):**"),
    ([1.5, 2.0, 3.0, 4.0, 5.0], "warning", "**Gröbste vorn (Rand):**"),
    ([4.0, 2.0, 1.5, 2.0, 3.0], "success", "**Optimum innen:**"),
    ([INF, 4.7, 2.3, 4.8, 20.7], "success", "**Optimum innen:**"),
])
def test_verdikt_stufenzahl(mediane, art, anfang):
    a, text = ev.verdict_stufenzahl(mediane)
    assert a == art and text.startswith(anfang)


def test_verdikt_stufenzahl_nennt_die_nachbarn():
    text = ev.verdict_stufenzahl([4.0, 2.0, 1.5, 2.5, 3.0])[1]
    assert "5 Stufen" in text and "9 Stufen" in text and "15 Stufen" in text and "2,00" in text and "2,50" in text


@pytest.mark.parametrize("mediane,erwartet", [
    ([INF, 7.92, 17.89, INF, INF], "mit 3 Stufen ist der Median instabil, mit 9 Stufen sind es 17,89."),
    ([4.0, 2.0, 1.5, INF, 3.0], "mit 5 Stufen sind es 2,00, mit 15 Stufen ist der Median instabil."),
    ([INF, INF, 2.0, INF, INF], "mit 5 Stufen ist der Median instabil, mit 15 Stufen ist der Median instabil."),
])
def test_verdikt_stufenzahl_bei_instabilen_nachbarn(mediane, erwartet):
    text = ev.verdict_stufenzahl(mediane)[1]
    assert "sind es instabil" not in text and text.endswith(erwartet), text


@pytest.mark.parametrize("modus,gemeinsam,getrennt,einzel,art,anfang", [
    ("gemeinsam", [INF] * 4, [2.0] * 4, [2.0] * 4, "error", "**Gemeinsame Tabelle instabil:**"),
    ("gemeinsam", [INF, 5.0, 5.0, 6.0], [2.0] * 4, [2.0] * 4, "warning", "**Teils instabil:**"),
    ("gemeinsam", [5.0] * 4, [2.0] * 4, [2.0] * 4, "info", "**Gemeinsam stabil:**"),
    ("getrennt", [INF] * 4, [INF, 2.0, 2.0, 2.0], [INF] * 8, "warning", "**Auch getrennt instabil:**"),
    ("getrennt", [INF] * 4, [2.05] * 4, [2.0] * 8, "success", "**Getrennt wie ein Wagen:**"),
    ("getrennt", [INF] * 4, [3.0] * 4, [2.0] * 8, "info", "**Getrennt stabil:**"),
])
def test_verdikt_zwei(modus, gemeinsam, getrennt, einzel, art, anfang):
    a, text = ev.verdict_zwei(modus, np.array(gemeinsam), np.array(getrennt), np.array(einzel))
    assert a == art and text.startswith(anfang)


@pytest.mark.parametrize("med,basis,ist_basis,art,anfang", [
    ([INF] * 5, [5, 4, 3, 2, 3], False, "error", "**Entwurf unbrauchbar:**"),
    ([9, 8, 7, 4, 3.5], [5, 4, 3, 2, 3], False, "error", "**Entwurf unbrauchbar:**"),
    ([5, 4, 3, 1.5, 3], [5, 4, 3, 1.5, 3], True, "info", "**Grundfall:**"),
    ([5, 4, 2.0, 1.95, 3], [5, 4, 3, 1.5, 3], False, "success", "**Die Stufenzahl bleibt:**"),
    ([5, 4, 1.5, 2.5, 3], [5, 4, 3, 1.5, 3], False, "warning", "**Die beste Stufenzahl verschiebt sich:**"),
])
def test_verdikt_entwurf(med, basis, ist_basis, art, anfang):
    a, text = ev.verdict_entwurf(med, basis, ist_basis)
    assert a == art and text.startswith(anfang)


def test_texte_fuer_zahlen():
    assert ev.jtext(INF) == "instabil" and ev.jtext(None) == "instabil" and ev.jtext(2.284) == "2,28" and ev.jtext(151.4) == "151"
    assert ev.ganz(117649) == "117 649" and ev.komma(-0.6180339, 3) == "-0,618"
    assert ev.feld([[1.0, None]]).tolist() == [[1.0, INF]]


def test_schwellen():
    assert (C.RASTER_ZU_GROB, C.DATEN_REICHEN_NICHT, C.NAH, C.ENTWURF_UNBRAUCHBAR) == (1.5, 1.25, 1.05, 3.0)
