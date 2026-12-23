"""Ein einzelner Lauf des Q-Learnings in reiner Python-Schleife (schneller als numpy bei einem Lauf), mit Zwischenständen.

Rechnet genau wie `akr_q.lerne` für den Wagen (zwei Zustandsgrößen, eine Stellgröße, omega = 1): gleiche Würfe, gleiche Reihenfolge der
Rechenschritte. Die Übereinstimmung prüft ein Test."""

import numpy as np

import akr_q as q
import akr_rng as rng
import akr_welt as w


def lerne_live(n_z: int, n_a: int, lauf: int, seed: int, marken, *, A: float = 2.0, L: float = 1.5, eps: float = 0.05, gamma: float = 0.9,
               T: int = 50, s: float = 0.2, r: float = 1.0):
    """Rückgabe {marke: (Q, N)} als Felder (n_z**2, n_a); `marken` sind Schrittzahlen, an denen der Stand festgehalten wird."""
    marken = sorted(marken)
    schritte = marken[-1]
    st = w.wagen(s=s, r=r)
    u = [float(v) for v in q.stufen(n_a, A)]
    idx = np.arange(schritte, dtype=np.uint64)
    stoerung = rng.normal(seed, rng.STROM_STOERUNG, lauf, idx).tolist()
    muenze = rng.uniform(seed, rng.STROM_ERKUNDEN, lauf, idx).tolist()
    zufall = (rng.roh(seed, rng.STROM_AKTION, lauf, idx) >> np.uint64(32)).tolist()
    n_ep = schritte // T + 1
    laeufe = np.array([lauf])
    starts = [w.start(st, seed, laeufe, e)[0].tolist() for e in range(n_ep)]
    nz1 = n_z - 1
    zeilen = n_z * n_z
    Q = [[0.0] * n_a for _ in range(zeilen)]
    N = [[0] * n_a for _ in range(zeilen)]

    def zelle(x1, x2):
        t1 = x1 / L
        t1 = -1.0 if t1 < -1.0 else (1.0 if t1 > 1.0 else t1)
        t2 = x2 / L
        t2 = -1.0 if t2 < -1.0 else (1.0 if t2 > 1.0 else t2)
        i = int((t1 + 1.0) * 0.5 * n_z)
        j = int((t2 + 1.0) * 0.5 * n_z)
        return (nz1 if i > nz1 else i) + n_z * (nz1 if j > nz1 else j)

    aus = {}
    offen = list(marken)
    x1, x2 = starts[0]
    z = zelle(x1, x2)
    for t in range(schritte):
        werte = Q[z]
        if muenze[t] < eps:
            a = (zufall[t] * n_a) >> 32
        else:
            a = werte.index(min(werte))
        ua = u[a]
        c = x1 * x1 + x2 * x2 + r * ua * ua
        x1, x2 = x1 + x2, x2 + (ua + s * stoerung[t])
        z2 = zelle(x1, x2)
        n = N[z][a] + 1
        N[z][a] = n
        werte[a] += (1.0 / n) * (c + gamma * min(Q[z2]) - werte[a])
        z = z2
        if (t + 1) % T == 0:
            x1, x2 = starts[(t + 1) // T]
            z = zelle(x1, x2)
        if t + 1 == offen[0]:
            offen.pop(0)
            aus[t + 1] = (np.array(Q), np.array(N))
    return aus
