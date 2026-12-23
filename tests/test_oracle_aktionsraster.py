"""Gegenproben mit anderem Rechenweg: reine Schleife je Lauf, Durchprobieren aller Rasterregeln, getrennte Simulation der zwei Wagen."""

import itertools

import numpy as np
import pytest

import akr_bestgitter as bg
import akr_live
import akr_q as q
import akr_rng as rng
import akr_welt as w


def _zelle_rein(x, n_z, L):
    s, faktor = 0, 1
    for xi in x:
        t = min(1.0, max(-1.0, xi / L))
        i = min(n_z - 1, int((t + 1.0) * 0.5 * n_z))
        s += faktor * i
        faktor *= n_z
    return s


def _referenz(strecke, n_z, n_a, lauf, seed, schritte, A=2.0, L=1.5, eps=0.05, gamma=0.9, T=50):
    """Q-Learning eines Laufs über `w.schritt` und Wörterbücher, ohne die Vektorschleife der Demo."""
    m = strecke.m
    stufen = q.stufen(n_a, A)
    aktionen = [np.array([stufen[(a // n_a ** j) % n_a] for j in range(m)]) for a in range(n_a ** m)]
    zahl = len(aktionen)
    Q, N = {}, {}
    ids = np.array([lauf], dtype=np.uint64)
    x = w.start(strecke, seed, ids, 0)
    z = _zelle_rein(x[0], n_z, L)
    for t in range(schritte):
        q_z = Q.setdefault(z, [0.0] * zahl)
        N.setdefault(z, [0] * zahl)
        if rng.uniform(seed, rng.STROM_ERKUNDEN, lauf, t) < eps:
            a = (int(rng.roh(seed, rng.STROM_AKTION, lauf, t)) >> 32) * zahl >> 32
        else:
            a = q_z.index(min(q_z))
        x, c = w.schritt(strecke, x, aktionen[a][None, :], seed, ids, t)
        z2 = _zelle_rein(x[0], n_z, L)
        N[z][a] += 1
        q_z[a] += (1.0 / N[z][a]) * (float(c[0]) + gamma * min(Q.get(z2, [0.0])) - q_z[a])
        z = z2
        if (t + 1) % T == 0:
            x = w.start(strecke, seed, ids, (t + 1) // T)
            z = _zelle_rein(x[0], n_z, L)
    return Q, N


@pytest.mark.parametrize("strecke,n_z,n_a,lauf", [(w.wagen(), 5, 5, 0), (w.wagen(), 9, 3, 3), (w.doppelwagen(), 3, 3, 1)],
                         ids=["wagen-5-5", "wagen-9-3", "zwei-wagen-3-3"])
def test_vektorschleife_gegen_reine_schleife(strecke, n_z, n_a, lauf):
    R, erg = q.lerne(strecke, [dict(n_z=n_z, n_a=n_a, lauf=lauf), dict(n_z=5, n_a=3, lauf=lauf + 1)], [700, 1500], 77)
    Q_vek, N_vek = erg[1500]
    Q_ref, N_ref = _referenz(strecke, n_z, n_a, lauf, 77, 1500)
    zahl = n_a ** strecke.m
    for z in range(n_z ** strecke.n):
        assert N_vek[z, :zahl].tolist() == N_ref.get(z, [0] * zahl), z
        assert Q_vek[z, :zahl] == pytest.approx(np.array(Q_ref.get(z, [0.0] * zahl)), abs=3e-11), z


@pytest.mark.parametrize("n_z,n_a,seed", [(5, 5, 1), (9, 15, 4), (13, 9, 1), (21, 31, 8)])
def test_live_lauf_ist_bit_gleich_mit_der_vektorschleife(n_z, n_a, seed):
    live = akr_live.lerne_live(n_z, n_a, 0, seed, [300, 4000])
    _, vek = q.lerne(w.wagen(), [dict(n_z=n_z, n_a=n_a, lauf=0)], [300, 4000], seed)
    for marke in (300, 4000):
        Q, N = vek[marke]
        assert np.array_equal(live[marke][0], Q[:, :n_a]) and np.array_equal(live[marke][1], N[:, :n_a])


def test_beste_rasterregel_gegen_alle_27_regeln():
    """Am Skalar mit 3 Zellen und 3 Stufen gibt es 27 Regeln; die Suche darf höchstens 2 % über der besten simulierten liegen."""
    st = w.skalar()
    regeln = np.array(list(itertools.product(range(3), repeat=3)), dtype=np.int64)
    R = q.Raster(st, [dict(n_z=3, n_a=3)] * len(regeln))
    J, weg = q.bewerte(R, regeln.reshape(-1), st, laeufe=200, T=500)
    werte = np.where(weg <= q.ANTEIL_WEG, J, np.inf)
    G = bg.Gitter(st, halb=(8.0,), punkte=(401,))
    pol, _ = bg.beste_regel(st, 3, 3, G=G)
    index = int(sum(int(a) * 3 ** (2 - i) for i, a in enumerate(pol)))
    assert regeln[index].tolist() == pol.tolist()
    assert werte[index] <= werte.min() * 1.02


def test_bewertung_gegen_reine_schleife():
    st = w.wagen()
    R = q.Raster(st, [dict(n_z=5, n_a=5)])
    pol = np.arange(25) % 3          # beliebige Regel mit kleinen Stufen
    J, weg = q.bewerte(R, pol, st, laeufe=4, T=200)
    summe, weg_ref = 0.0, []
    for lauf in range(4):
        x = w.start(st, q.SEED_BEWERTEN, np.array([lauf]), 0)
        mx = 0.0
        for t in range(200):
            a = pol[_zelle_rein(x[0], 5, 1.5)]
            x, c = w.schritt(st, x, np.array([[q.stufen(5, 2.0)[a]]]), q.SEED_BEWERTEN, np.array([lauf]), t)
            if t >= q.EINLAUF:
                summe += float(c[0])
            if t >= 100:
                mx = max(mx, float(np.max(np.abs(x))))
        weg_ref.append(mx > q.GRENZE_WEG)
    assert J[0] == pytest.approx(summe / (4 * 100), rel=1e-9)
    assert weg[0] == pytest.approx(np.mean(weg_ref))


def test_zwei_getrennte_tabellen_auf_dem_zwei_wagen_system():
    """Die zusammengesetzte Regel (Zelle = z1 + n_z^2 z2, Aktion = a1 + n_a a2) muss dasselbe tun wie jede Einzelregel an ihrem Wagen."""
    st2 = w.doppelwagen()
    n_z, n_a = 3, 3
    pol1 = (np.arange(n_z ** 2) * 7 + 1) % n_a
    pol2 = (np.arange(n_z ** 2) * 5 + 2) % n_a
    kombi = q.kombiniere(pol1, pol2, n_z, n_a)
    R = q.Raster(st2, [dict(n_z=n_z, n_a=n_a)])
    ids = np.arange(3)
    x = w.start(st2, 5, ids, 0)
    for t in range(60):
        a = kombi[R.zustand(x, np.zeros(3, dtype=np.int64))]
        u = R.u[0, a]
        for k in range(3):
            eigen1 = q.stufen(n_a, 2.0)[pol1[_zelle_rein(x[k, :2], n_z, 1.5)]]
            eigen2 = q.stufen(n_a, 2.0)[pol2[_zelle_rein(x[k, 2:], n_z, 1.5)]]
            assert (u[k, 0], u[k, 1]) == (eigen1, eigen2)
        x, _ = w.schritt(st2, x, u, 5, ids, t)


def test_zwei_wagen_sind_zwei_wagen():
    """Die Wagen beeinflussen sich nicht: die Matrizen des Zwei-Wagen-Systems sind blockweise die des einzelnen."""
    st1, st2 = w.wagen(), w.doppelwagen()
    assert np.array_equal(st2.A[:2, :2], st1.A) and np.array_equal(st2.A[2:, 2:], st1.A)
    assert not st2.A[:2, 2:].any() and not st2.A[2:, :2].any() and not st2.B[:2, 1].any() and not st2.B[2:, 0].any()
    K1, K2 = w.riccati(st1)[1], w.riccati(st2)[1]
    assert K2[0, :2] == pytest.approx(K1[0], abs=1e-9) and K2[0, 2:] == pytest.approx([0, 0], abs=1e-9)
