"""Grundbausteine: Zufall, Strecke, die linearen Lernverfahren (soweit die Demo sie nutzt) und die Handrechnungen der App."""

import math

import numpy as np
import pytest

import akr_constants as C
import akr_q as q
import akr_rng as rng
import akr_verfahren as v
import akr_welt as w

WAGEN = w.wagen()
K_OPT = w.riccati(WAGEN)[1]
K0 = 0.6 * K_OPT


# ------------------------------------------------------------------ Zufall

def _splitmix_rein(seed, i):
    maske = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & maske
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & maske
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & maske
    return z ^ (z >> 31)


def test_splitmix_gegen_reine_ganzzahlrechnung():
    assert tuple(int(x) for x in rng.splitmix_u64(0, np.arange(3))) == rng.REFERENZ_SEED0
    idx = [0, 1, 5, 1 << 40, (1 << 48) + 7]
    assert [int(x) for x in rng.splitmix_u64(1234567, np.array(idx, dtype=np.uint64))] == [_splitmix_rein(1234567, i) for i in idx]


def test_eigener_logarithmus_und_normalquantile():
    x = np.concatenate([np.linspace(1e-12, 1.0, 5001), np.array([1e-300, 0.5, 2.0, 1e10])])
    assert np.max(np.abs(rng.ln(x) - np.log(x)) / np.maximum(1.0, np.abs(np.log(x)))) < 1e-15
    for p in (1e-10, 0.001, 0.02425, 0.1, 0.5, 0.9, 0.975, 0.999, 1 - 1e-10):
        z = float(rng.normal_aus_uniform(p))
        assert 0.5 * math.erfc(-z / math.sqrt(2)) == pytest.approx(p, rel=1e-6, abs=1e-12)


def test_normalwerte_momente_und_stapelung():
    z = rng.normal(1, rng.STROM_STOERUNG, 0, np.arange(400_000))
    assert abs(z.mean()) < 0.005 and abs(z.std() - 1) < 0.005 and abs((z ** 3).mean()) < 0.02 and abs((z ** 4).mean() - 3) < 0.05
    alle = rng.normal(7, rng.STROM_START, np.arange(10), 3)
    assert np.array_equal(alle[4:6], rng.normal(7, rng.STROM_START, np.arange(4, 6), 3))


# ------------------------------------------------------------------ Strecke

def test_skalar_ist_der_goldene_schnitt():
    st = w.skalar()
    P, K = w.riccati(st)
    phi = (1 + 5 ** 0.5) / 2
    assert P[0, 0] == pytest.approx(phi, abs=1e-10) and K[0, 0] == pytest.approx(1 / phi, abs=1e-10)
    assert w.kosten_optimal(st) == pytest.approx(0.25 * phi, abs=1e-10) == pytest.approx(w.kosten(st, K), abs=1e-10)


def test_wagen_kosten_ab_ort_eins():
    P, _ = w.riccati(WAGEN)
    assert P[0, 0] == pytest.approx(2.94712, abs=1e-5)


@pytest.mark.parametrize("strecke", [w.skalar(), WAGEN, w.doppelwagen()], ids=lambda s: s.name)
def test_optimum_ist_minimum_und_formel_gegen_simulation(strecke):
    _, K = w.riccati(strecke)
    assert np.max(np.abs(w.gradient(strecke, K))) < 1e-8
    K2 = K * 0.8
    assert w.kosten(strecke, K2) > w.kosten_optimal(strecke)
    sim = w.kosten_simuliert(strecke, lambda x: w.linear(K2, x))
    assert sim == pytest.approx(w.kosten(strecke, K2), rel=0.02)


def test_instabil_ist_unendlich():
    assert w.kosten(w.skalar(), [[0.0]]) == float("inf") and w.kosten(w.skalar(), [[2.1]]) == float("inf")


# ------------------------------------------------------------------ Lineare Lernverfahren (Vergleichswert der Demo)

def test_episode_gegen_schritt_fuer_schritt():
    lauf = np.array([3, 17, 40])
    X, U, _, kosten = w.episode(WAGEN, K0, 0.3, 7, 11, lauf, 4)
    x = w.start(WAGEN, 11, lauf, 4)
    for t in range(7):
        g = 4 * 7 + t
        u = w.linear(K0, x)
        u[:, 0] += 0.3 * rng.normal(11, rng.STROM_POLITIK, lauf, g)
        x_neu, c = w.schritt(WAGEN, x, u, 11, lauf, g)
        assert np.array_equal(U[:, t], u) and np.array_equal(kosten[:, t], c) and np.array_equal(X[:, t + 1], x_neu)
        x = x_neu


VERFAHREN = {"reinforce": lambda laeufe, b: v.reinforce(WAGEN, K0, b, laeufe, 5, sigma=0.3, alpha=0.05),
             "kritiker": lambda laeufe, b: v.kritiker_regel(WAGEN, K0, b, laeufe, 5)}


@pytest.mark.parametrize("name", list(VERFAHREN))
def test_lauf_haengt_nicht_von_den_anderen_ab(name):
    alle = VERFAHREN[name](np.arange(4), [1600, 3200])
    einer = VERFAHREN[name](np.array([2]), [3200])
    assert alle[3200][2] == pytest.approx(einer[3200][0], rel=1e-9)
    assert not np.array_equal(alle[1600], alle[3200])


@pytest.mark.parametrize("name,budget,grenze", [("reinforce", 20_000, 1.05), ("kritiker", 1_000, 1.02)])
def test_lineares_verfahren_kommt_an(name, budget, grenze):
    z = v.kennzahlen(v.kosten_verhaeltnis(WAGEN, VERFAHREN[name](np.arange(8), [budget])[budget]))
    assert z["median"] <= grenze and z["instabil"] == 0


def test_kritiker_trifft_die_exakte_wertmatrix():
    L = np.arange(3)
    X, U, _, kosten = w.episode(WAGEN, K0, 0.5, 20_000, 2, L, 0)
    kr = v.Kritiker(3, 2, 1)
    kr.neu(np.moveaxis(X[:, :-1], 1, 0), np.moveaxis(U, 1, 0), kosten.T, np.moveaxis(X[:, 1:], 1, 0))
    K = np.broadcast_to(K0, (3, 1, 2))
    P = w.p_von(WAGEN, K0)
    A, B = WAGEN.A, WAGEN.B
    wahr = np.block([[WAGEN.Q + A.T @ P @ A, A.T @ P @ B], [B.T @ P @ A, WAGEN.R + B.T @ P @ B]])
    assert kr.h(K) == pytest.approx(np.broadcast_to(wahr, (3, 3, 3)), rel=0.05, abs=0.05)


def test_kennzahlen_zaehlen_instabile_getrennt():
    z = v.kennzahlen(np.array([1.0, 1.1, 1.2, np.inf, np.nan]))
    assert z == dict(median=1.2, q90=np.inf, instabil=0.4)
    assert v.kosten_verhaeltnis(WAGEN, np.array([K_OPT, 0 * K_OPT, np.nan * K_OPT]))[0] == pytest.approx(1.0)


# ------------------------------------------------------------------ Handrechnungen der App und der README

def test_stufen_liegen_gleich_weit_und_nach_betrag_sortiert():
    assert q.stufen(5, 2.0).tolist() == [0.0, 1.0, -1.0, 2.0, -2.0]
    assert q.stufen(9, 2.0).tolist() == [0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0]
    assert q.stufen(31, 2.0)[0] == 0.0 and len(q.stufen(31, 2.0)) == 31


@pytest.mark.parametrize("n_a,naechste,abstand,aufpreis", [(5, -1.0, 0.382, 0.382), (9, -0.5, 0.118, 0.0364)])
def test_aufpreis_der_stufen_am_skalar(n_a, naechste, abstand, aufpreis):
    """x = 1: beste Aktion -P/(1+P) = -0,618; Mehrkosten eines Schritts mit u statt u* sind (R + P) (u - u*)^2."""
    st = w.skalar()
    P = w.riccati(st)[0][0, 0]
    u_stern = -P / (1 + P)
    assert u_stern == pytest.approx(-0.618, abs=5e-4)
    stufen = q.stufen(n_a, 2.0)
    u = stufen[np.argmin(np.abs(stufen - u_stern))]
    assert u == naechste
    assert abs(u - u_stern) == pytest.approx(abstand, abs=5e-4)
    assert (1 + P) * (u - u_stern) ** 2 == pytest.approx(aufpreis, abs=5e-4)
    # dieselbe Zahl auf einem zweiten Weg: Kosten eines Schritts plus Wert des Folgezustands
    wert = lambda a: 1 + a * a + P * (1 + a) ** 2
    assert wert(u) - wert(u_stern) == pytest.approx(aufpreis, abs=5e-4)


def test_ein_q_schritt_am_wagen():
    st = w.wagen(s=0.0)
    x = np.array([[1.2, 0.0]])
    u = np.array([[-2.0]])
    neu, c = w.schritt(st, x, u, 1, np.array([0]), 0)
    assert c[0] == pytest.approx(5.44) and neu[0].tolist() == pytest.approx([1.2, -2.0])
    R = q.Raster(st, [dict(n_z=3, n_a=5, L=1.5)])
    assert int(R.zustand(x)[0]) == 2 + 3 * 1 and int(R.zustand(neu)[0]) == 2 + 3 * 0
    assert 0 + (1.0 / 1) * (c[0] + C.GAMMA * 0.0 - 0.0) == pytest.approx(5.44)


def test_tabellengroessen():
    assert 7 ** 2 * 7 == 343 and 7 ** 4 * 7 ** 2 == 117_649
    R = q.Raster(w.doppelwagen(), [dict(n_z=7, n_a=7)])
    assert int(R.S[0]) * int(R.na[0]) == 117_649
    R = q.Raster(WAGEN, [dict(n_z=7, n_a=7)])
    assert int(R.S[0]) * int(R.na[0]) == 343


def test_lernraten():
    assert q.lernraten(1.0, 4).tolist() == [1.0, 1.0, 0.5, 1 / 3, 0.25]
    assert q.lernraten(0.6, 3)[2] == pytest.approx(2 ** -0.6, rel=1e-12)
