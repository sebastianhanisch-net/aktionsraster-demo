"""Q-Learning mit gestuftem Zustand und gestufter Aktion, vektorisiert über viele Läufe (Grundlage der vorgerechneten Zahlen).

Kosten werden minimiert, diskontiert mit gamma. Episoden mit T Schritten, Startzustände wie im Kern (`w.start`), epsilon-gierig,
Lernrate N(z,a)^-omega (bei omega = 1 genau 1/N). Zustandsraster: n_z gleich breite Zellen je Zustandsgröße in [-L, L], außerhalb an den
Rand geklemmt. Aktionen: n_a gleich weit liegende Stufen in [-A, A] je Stellgröße, sortiert nach Betrag (bei gleichem Betrag die positive
zuerst), damit ein Gleichstand die kleinste Stellgröße wählt. Endregel: gierig unter den besuchten Aktionen, in unbesuchten Zellen die
kleinste Stufe. Zufall: Störung `STROM_STOERUNG` mit Zähler t*m+j (wie `w.schritt`), Münze `STROM_ERKUNDEN`, Zufallsaktion `STROM_AKTION`,
je mit Zähler t. Es wird nur elementweise gerechnet, die Läufe sind auf jeder Plattform gleich."""

import numpy as np

import akr_rng as rng
import akr_welt as w

GRENZE_WEG = 10.0        # |x| darüber gilt als weggelaufen
ANTEIL_WEG = 0.01        # mehr als dieser Anteil weggelaufener Bewertungsläufe: Regel gilt als instabil
SEED_BEWERTEN, LAEUFE_BEWERTEN, T_BEWERTEN, EINLAUF = 9001, 200, 500, 100


def stufen(n_a: int, A: float) -> np.ndarray:
    """n_a gleich weit liegende Stufen in [-A, A], sortiert nach Betrag."""
    v = np.linspace(-A, A, n_a)
    v = np.where(np.abs(v) < 1e-12, 0.0, v)
    return v[np.lexsort((-v, np.abs(v).round(12)))]


class Raster:
    """Raster vieler Läufe; je Lauf (n_z, n_a, A, L). Alle Tabellen liegen hintereinander in einem Feld."""

    def __init__(self, strecke, konfs):
        self.st = strecke
        self.K = len(konfs)
        n, m = strecke.n, strecke.m
        self.n_z = np.array([c["n_z"] for c in konfs], dtype=np.int64)
        self.L = np.array([float(c.get("L", 1.5)) for c in konfs])
        self.S = self.n_z ** n
        self.off = np.concatenate([[0], np.cumsum(self.S)[:-1]])
        self.na = np.array([c["n_a"] ** m for c in konfs], dtype=np.int64)
        self.Amax = int(self.na.max())
        self.u = np.zeros((self.K, self.Amax, m))
        for i, c in enumerate(konfs):
            lv = stufen(c["n_a"], float(c.get("A", 2.0)))
            for a in range(c["n_a"] ** m):
                for j in range(m):
                    self.u[i, a, j] = lv[(a // c["n_a"] ** j) % c["n_a"]]

    def zustand(self, x, sel=None):
        """Zellennummer je Zustand x (Zeilen, n); erste Zustandsgröße läuft am schnellsten."""
        L = self.L if sel is None else self.L[sel]
        n_z = self.n_z if sel is None else self.n_z[sel]
        t = np.clip(x / L[:, None], -1.0, 1.0)
        i = np.floor((t + 1.0) * 0.5 * n_z[:, None]).astype(np.int64)
        i = np.minimum(i, n_z[:, None] - 1)
        s, faktor = i[:, 0].copy(), n_z.copy()
        for d in range(1, x.shape[1]):
            s = s + faktor * i[:, d]
            faktor = faktor * n_z
        return s


def _uebergang(st):
    """Wie `w.uebergang` (gleiche Reihenfolge der Summen), aber ohne die Glieder mit Faktor null; ohne Stellgrenze."""
    assert st.u_max is None
    qz = [(i, j, st.Q[i, j]) for i in range(st.n) for j in range(st.n) if st.Q[i, j] != 0]
    rz = [(i, j, st.R[i, j]) for i in range(st.m) for j in range(st.m) if st.R[i, j] != 0]
    az = [[(k, st.A[i, k]) for k in range(st.n) if st.A[i, k] != 0] for i in range(st.n)]
    bz = [[(j, st.B[i, j]) for j in range(st.m) if st.B[i, j] != 0] for i in range(st.n)]

    def weiter(x, u, stoerung):
        c = 0.0
        for i, j, q in qz:
            c = c + (x[:, i] * x[:, j] if q == 1.0 else q * x[:, i] * x[:, j])
        for i, j, r in rz:
            c = c + (u[:, i] * u[:, j] if r == 1.0 else r * u[:, i] * u[:, j])
        v = [u[:, j] + st.s * stoerung[:, j] for j in range(st.m)]
        neu = np.empty_like(x)
        for i in range(st.n):
            summe = 0.0
            for k, a in az[i]:
                summe = summe + (x[:, k] if a == 1.0 else a * x[:, k])
            for j, b in bz[i]:
                summe = summe + (v[j] if b == 1.0 else b * v[j])
            neu[:, i] = summe
        return neu, c

    return weiter


def lernraten(omega: float, max_n: int) -> np.ndarray:
    """N^-omega für N = 1 .. max_n (Index 0 unbenutzt). Bei omega = 1 genau 1/N (nur Grundrechenarten)."""
    n = np.arange(1, max_n + 1, dtype=np.float64)
    werte = 1.0 / n if omega == 1.0 else np.exp(-omega * rng.ln(n))
    return np.concatenate([[1.0], werte])


def lerne(strecke, konfs, marken, seed: int, *, eps=0.05, omega=1.0, gamma=0.9, T=50, block=2000):
    """konfs: Liste dict(n_z, n_a, lauf, [A, L, eps, omega, gamma]). Rückgabe (Raster, {marke: (Q, N)})."""
    R = Raster(strecke, konfs)
    K, m = R.K, strecke.m
    laeufe = np.array([c["lauf"] for c in konfs])
    ids, sinv = np.unique(laeufe, return_inverse=True)
    ids = ids.astype(np.uint64)
    Q = np.zeros((int(R.S.sum()), R.Amax))
    for i in range(K):
        Q[R.off[i]:R.off[i] + R.S[i], R.na[i]:] = np.inf
    N = np.zeros(Q.shape, dtype=np.int32)
    Qf, Nf = Q.reshape(-1), N.reshape(-1)
    eps = np.array([c.get("eps", eps) for c in konfs])
    om = np.array([float(c.get("omega", omega)) for c in konfs])
    gam = np.array([c.get("gamma", gamma) for c in konfs])
    zeile = np.arange(K)
    off_za = R.off * R.Amax
    om_werte, om_i = np.unique(om, return_inverse=True)
    tabelle = np.stack([lernraten(float(o), max(marken)) for o in om_werte])
    weiter = _uebergang(strecke)

    x = w.start(strecke, seed, ids, 0)[sinv]
    s = R.zustand(x)
    offen = sorted(marken)
    letzte = offen[-1]
    aus = {}
    for t in range(letzte):
        b = t % block
        if b == 0:
            zr = np.arange(t, t + block, dtype=np.uint64)[:, None]
            zm = (np.arange(t, t + block, dtype=np.uint64)[:, None, None] * np.uint64(m) + np.arange(m, dtype=np.uint64)[None, None, :])
            noise = rng.normal(seed, rng.STROM_STOERUNG, ids[None, :, None], zm)
            muenze = rng.uniform(seed, rng.STROM_ERKUNDEN, ids[None, :], zr)
            zufall = rng.roh(seed, rng.STROM_AKTION, ids[None, :], zr) >> np.uint64(32)
        a = np.argmin(Q[R.off + s], axis=1)
        a_zuf = ((zufall[b][sinv] * R.na.astype(np.uint64)) >> np.uint64(32)).astype(np.int64)
        a = np.where(muenze[b][sinv] < eps, a_zuf, a)
        x, c = weiter(x, R.u[zeile, a], noise[b][sinv])
        s2 = R.zustand(x)
        flach = off_za + s * R.Amax + a
        n_neu = Nf[flach] + 1
        Nf[flach] = n_neu
        ziel = c + gam * Q[R.off + s2].min(axis=1)
        Qf[flach] += tabelle[om_i, n_neu] * (ziel - Qf[flach])
        s = s2
        if (t + 1) % T == 0:
            x = w.start(strecke, seed, ids, (t + 1) // T)[sinv]
            s = R.zustand(x)
        if offen and t + 1 == offen[0]:
            offen.pop(0)
            aus[t + 1] = (Q.copy(), N.copy())
    return R, aus


def regel_aus(Q, N):
    """Aktionsindex je Tabellenzeile: gierig unter den besuchten Aktionen, sonst 0 (kleinster Betrag)."""
    return np.argmin(np.where(N > 0, Q, np.inf), axis=1)


def kombiniere(pol1, pol2, n_z: int, n_a: int):
    """Zwei Regeln für je einen Wagen (Aktionsindex je Zelle) als Regel für das Zwei-Wagen-System: Zelle = z1 + n_z^2 * z2,
    Aktion = a1 + n_a * a2 (dieselbe Zählweise wie `Raster`)."""
    s = np.arange(n_z ** 4)
    return pol1[s % n_z ** 2] + n_a * pol2[s // n_z ** 2]


def besucht(R, N):
    """Je Lauf der Anteil besuchter Einträge (Zelle, Stufe) und der Anteil besuchter Zellen."""
    zellen, zust = np.zeros(R.K), np.zeros(R.K)
    for i in range(R.K):
        b = N[R.off[i]:R.off[i] + R.S[i], :R.na[i]]
        zellen[i], zust[i] = np.mean(b > 0), np.mean(b.sum(axis=1) > 0)
    return zellen, zust


def bewerte(R, regeln, strecke, seed=SEED_BEWERTEN, laeufe=LAEUFE_BEWERTEN, T=T_BEWERTEN, einlauf=EINLAUF, grenze=GRENZE_WEG, block=40000):
    """Simulierte mittlere Kosten je Schritt jeder Tabellenregel (gleiche Würfe für alle) und Anteil Läufe mit |x| > grenze in den
    letzten 100 Schritten."""
    J, weg = np.zeros(R.K), np.zeros(R.K)
    je = max(1, block // laeufe)
    lauf = np.arange(laeufe)
    zm = np.arange(T, dtype=np.uint64)[:, None, None] * np.uint64(strecke.m) + np.arange(strecke.m, dtype=np.uint64)[None, None, :]
    noise = rng.normal(seed, rng.STROM_STOERUNG, lauf[None, :, None], zm)
    for a0 in range(0, R.K, je):
        idx = np.arange(a0, min(R.K, a0 + je))
        sel, lv = np.repeat(idx, laeufe), np.tile(lauf, len(idx))
        x = w.start(strecke, seed, lauf, 0)[lv]
        summe, mx = np.zeros(len(sel)), np.zeros(len(sel))
        off = R.off[sel]
        for t in range(T):
            a = regeln[off + R.zustand(x, sel)]
            x, c = w.uebergang(strecke, x, R.u[sel, a], noise[t][lv])
            if t >= einlauf:
                summe += c
            if t >= T - 100:
                mx = np.maximum(mx, np.max(np.abs(x), axis=1))
        J[idx] = summe.reshape(len(idx), laeufe).mean(axis=1) / (T - einlauf)
        weg[idx] = (mx.reshape(len(idx), laeufe) > grenze).mean(axis=1)
    return J, weg


def j_stern_sim(strecke, seed=SEED_BEWERTEN, laeufe=LAEUFE_BEWERTEN, T=T_BEWERTEN, einlauf=EINLAUF) -> float:
    """Kosten der besten linearen Regel (Riccati) unter denselben Würfen wie `bewerte`: Nenner aller Verhältnisse."""
    _, K = w.riccati(strecke)
    return w.kosten_simuliert(strecke, lambda x: w.linear(K, x), seed=seed, laeufe=laeufe, T=T, einlauf=einlauf)


def verhaeltnis(J, weg, j_stern):
    """J/J* je Regel; instabil (mehr als ANTEIL_WEG der Bewertungsläufe weggelaufen) wird inf."""
    return np.where(weg <= ANTEIL_WEG, J / j_stern, np.inf)
