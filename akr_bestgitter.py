"""Beste gefundene Regel auf dem Raster **ohne Lernen** (Stufungsfehler allein): das Modell der Strecke ist bekannt.

Modell: feines Gitter über dem Zustand, lineare Interpolation; die Störung greift nur in der letzten Zustandsgröße an und wird als Matrix
gefaltet. Politikiteration über die Rasterzellen aus mehreren Startregeln: die beste gefundene Regel, **kein** bewiesenes Optimum. J/J* wird danach
simuliert (wie bei den gelernten Regeln, nicht aus dem Gittermodell)."""

import numpy as np

import akr_q as q
import akr_welt as w


class Gitter:
    def __init__(self, st, halb=(6.0, 4.0), punkte=(121, 101)):
        assert st.m == 1 and np.all(st.B[:-1] == 0) and st.B[-1, 0] == 1
        self.st = st
        self.achsen = [np.linspace(-h, h, p) for h, p in zip(halb, punkte)]
        self.form = tuple(punkte)
        netz = np.meshgrid(*self.achsen, indexing="ij")
        self.X = np.stack([g.reshape(-1) for g in netz], axis=1)
        self.N = len(self.X)
        self.cx = np.einsum("ij,jk,ik->i", self.X, st.Q, self.X)
        self.cache = {}
        a = self.achsen[-1]
        h = a[1] - a[0]
        z = np.linspace(-6, 6, 2401)
        g = np.exp(-0.5 * z * z)
        g /= g.sum()
        P = np.zeros((len(a), len(a)))
        for j, m in enumerate(a):
            p = (np.clip(m + st.s * z, a[0], a[-1]) - a[0]) / h
            i = np.minimum(p.astype(np.int64), len(a) - 2)
            f = p - i
            P[j] = np.bincount(i, weights=g * (1 - f), minlength=len(a)) + np.bincount(i + 1, weights=g * f, minlength=len(a))
        self.P = P

    def uebergang(self, u):
        """Nachbarpunkte und Gewichte des Zielzustands x' = A x + B u (ohne Störung) je Gitterpunkt."""
        key = round(float(u), 12)
        if key not in self.cache:
            st = self.st
            ziel = self.X @ st.A.T + st.B[:, 0] * u
            ecken = [(np.zeros(self.N, dtype=np.int64), np.ones(self.N))]
            for d, a in enumerate(self.achsen):
                p = (np.clip(ziel[:, d], a[0], a[-1]) - a[0]) / (a[1] - a[0])
                i = np.minimum(p.astype(np.int64), len(a) - 2)
                f = p - i
                weite = int(np.prod(self.form[d + 1:]))
                ecken = [(k + (i + o) * weite, g * (f if o else 1 - f)) for k, g in ecken for o in (0, 1)]
            self.cache[key] = (np.stack([k for k, _ in ecken], axis=1).astype(np.int32), np.stack([g for _, g in ecken], axis=1))
        return self.cache[key]

    def glaette(self, h):
        return (h.reshape(-1, len(self.achsen[-1])) @ self.P.T).reshape(-1)

    def streue(self, masse):
        return (masse.reshape(-1, len(self.achsen[-1])) @ self.P).reshape(-1)


def _bewerte(G, werte, zelle, pol, h, mu, tol=1e-6):
    """Mittlere Kosten, relative Werte und stationäre Verteilung der Regel `pol` im Gittermodell."""
    st = G.st
    a_pts = pol[zelle]
    idx = np.empty((G.N, 2 ** st.n), dtype=np.int32)
    gew = np.empty((G.N, 2 ** st.n))
    for a in np.unique(a_pts):
        i, g = G.uebergang(werte[a])
        m = a_pts == a
        idx[m], gew[m] = i[m], g[m]
    c = G.cx + st.R[0, 0] * werte[a_pts] ** 2
    flach, rho_alt = idx.reshape(-1), np.inf
    for it in range(1, 4001):
        neu = G.streue(np.bincount(flach, weights=(mu[:, None] * gew).reshape(-1), minlength=G.N))
        neu /= neu.sum()
        d = np.abs(neu - mu).sum()
        mu = neu
        if it % 10 == 0:
            rho = float(mu @ c)
            if d < 1e-5 and abs(rho - rho_alt) < tol * max(1.0, rho):
                break
            rho_alt = rho
    rho = float(mu @ c)
    mitte = G.N // 2
    for _ in range(2000):
        neu = c + np.einsum("ij,ij->i", gew, G.glaette(h)[idx])
        neu -= neu[mitte]
        d = np.max(np.abs(neu - h))
        h = neu
        if d < 1e-4:
            break
    return rho, h, mu


def beste_regel(st, n_z, n_a, A=2.0, L=1.5, G=None, starts=(1.0, 0.6, 1.4), max_runden=30):
    """Rückgabe: Aktionsindex je Rasterzelle (Reihenfolge wie `akr_q.Raster.zustand`) und Kosten im Gittermodell."""
    G = Gitter(st) if G is None else G
    R = q.Raster(st, [dict(n_z=n_z, n_a=n_a, A=A, L=L)])
    zelle = R.zustand(G.X, np.zeros(G.N, dtype=np.int64))
    nz = n_z ** st.n
    werte = q.stufen(n_a, A)
    _, Ks = w.riccati(st)
    t = (np.arange(n_z) + 0.5) / n_z * 2 - 1
    Z = np.stack([(t * L)[(np.arange(nz) // n_z ** d) % n_z] for d in range(st.n)], axis=1)
    bestes = (np.inf, None)
    for f in starts:
        u0 = -(Z @ (f * Ks).T)[:, 0]
        pol = np.argmin(np.abs(u0[:, None] - werte[None, :]), axis=1)
        h, mu = np.zeros(G.N), np.full(G.N, 1.0 / G.N)
        rho, h, mu = _bewerte(G, werte, zelle, pol, h, mu)
        for _ in range(max_runden):
            gew_mu = mu + 1e-9
            score = np.empty((nz, len(werte)))
            H = G.glaette(h)
            for a in range(len(werte)):
                idx, gew = G.uebergang(werte[a])
                qa = G.cx + st.R[0, 0] * werte[a] ** 2 + np.einsum("ij,ij->i", gew, H[idx])
                score[:, a] = np.bincount(zelle, weights=gew_mu * qa, minlength=nz)
            neu = np.argmin(score, axis=1)
            gewinn = score[np.arange(nz), pol] - score[np.arange(nz), neu]
            if not np.any(gewinn > 1e-9):
                break
            rho2, h2, mu2 = _bewerte(G, werte, zelle, neu, h, mu)
            if rho2 < rho - 1e-6:
                pol, rho, h, mu = neu, rho2, h2, mu2
                continue
            besser = False
            for z in np.argsort(-gewinn)[:4]:
                if gewinn[z] <= 1e-9:
                    break
                p2 = pol.copy()
                p2[z] = neu[z]
                rho2, h2, mu2 = _bewerte(G, werte, zelle, p2, h, mu)
                if rho2 < rho - 1e-6:
                    pol, rho, h, mu, besser = p2, rho2, h2, mu2, True
                    break
            if not besser:
                break
        if rho < bestes[0]:
            bestes = (rho, pol.copy())
    return bestes[1], bestes[0]
