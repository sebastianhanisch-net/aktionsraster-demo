"""Erzeugt `akr_daten.json` (die vorgerechneten Reihen der Demo). Alle Zahlen kommen aus den Modulen der Demo.

Aufruf (aus dem Demo-Ordner):
    python tools/akr_erzeugen.py                 alle Stufen rechnen und schreiben
    python tools/akr_erzeugen.py --stufe haupt    nur eine Stufe
    python tools/akr_erzeugen.py --check          alles neu rechnen und mit der Datei vergleichen (Endwert 1 bei Abweichung)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import akr_bestgitter as bg  # noqa: E402
import akr_constants as C  # noqa: E402
import akr_q as q  # noqa: E402
import akr_verfahren as v  # noqa: E402
import akr_welt as w  # noqa: E402

ZIEL = ROOT / "akr_daten.json"


def rund(x, stellen=5):
    """Verschachtelte Felder runden; inf und nan werden zu None (JSON)."""
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, list):
        return [rund(y, stellen) for y in x]
    if not np.isfinite(x):
        return None
    return round(float(x), stellen)


def werte_je_marke(st, R, erg, marken, j_stern):
    """{Marke: J/J* je Lauf} (inf = instabil) und {Marke: Anteil besuchter Einträge je Lauf}."""
    aus, bes = {}, {}
    for marke in marken:
        Q, N = erg[marke]
        J, weg = q.bewerte(R, q.regel_aus(Q, N), st)
        aus[marke] = q.verhaeltnis(J, weg, j_stern)
        bes[marke] = q.besucht(R, N)[0]
    return aus, bes


def stufe_abstimmung():
    """Einstellung (epsilon, omega, gamma) nach dem mittleren Rang der Mediane über Zellen und Budgets, Zufalls-Seed 500."""
    st = w.wagen()
    j_stern = q.j_stern_sim(st)
    gitter = [dict(eps=e, omega=o, gamma=g) for e in C.ABSTIMM_GITTER["eps"] for o in C.ABSTIMM_GITTER["omega"] for g in C.ABSTIMM_GITTER["gamma"]]
    konfs = [dict(n_z=nz, n_a=na, lauf=l, **cfg) for cfg in gitter for nz, na in C.ABSTIMM_ZELLEN for l in range(C.ABSTIMM_LAEUFE)]
    R, erg = q.lerne(st, konfs, C.ABSTIMM_MARKEN, C.SEED_ABSTIMMEN)
    werte, _ = werte_je_marke(st, R, erg, C.ABSTIMM_MARKEN, j_stern)
    raenge = np.zeros(len(gitter))
    for marke in C.ABSTIMM_MARKEN:
        med = np.median(werte[marke].reshape(len(gitter), len(C.ABSTIMM_ZELLEN), C.ABSTIMM_LAEUFE), axis=2)
        for z in range(len(C.ABSTIMM_ZELLEN)):
            raenge += np.argsort(np.argsort(med[:, z], kind="stable"), kind="stable") + 1
    raenge /= len(C.ABSTIMM_MARKEN) * len(C.ABSTIMM_ZELLEN)
    ordnung = np.argsort(raenge, kind="stable")
    return {"gewaehlt": gitter[int(ordnung[0])], "beste": [[gitter[int(i)], round(float(raenge[i]), 3)] for i in ordnung[:5]]}


def stufe_haupt():
    st = w.wagen()
    j_stern = q.j_stern_sim(st)
    konfs = [dict(n_z=nz, n_a=na, lauf=l) for nz in C.N_Z for na in C.N_A for l in range(C.LAEUFE)]
    R, erg = q.lerne(st, konfs, C.MARKEN, C.SEED_MESSEN)
    werte, bes = werte_je_marke(st, R, erg, C.MARKEN, j_stern)
    form = (len(C.N_Z), len(C.N_A), C.LAEUFE)
    return {"j_stern": round(float(j_stern), 7), "werte": {str(m): rund(werte[m].reshape(form)) for m in C.MARKEN},
            "besucht": {str(m): rund(bes[m].reshape(form).mean(axis=2), 4) for m in C.MARKEN}}


def stufe_beste():
    st = w.wagen()
    j_stern = q.j_stern_sim(st)
    G = bg.Gitter(st)
    J_tab, regeln = [], {}
    for nz in C.N_Z:
        zeile = []
        for na in C.N_A:
            pol, _ = bg.beste_regel(st, nz, na, A=C.A_STUFEN, L=C.L_RASTER, G=G)
            R = q.Raster(st, [dict(n_z=nz, n_a=na)])
            J, weg = q.bewerte(R, pol, st)
            zeile.append(float(q.verhaeltnis(J, weg, j_stern)[0]))
            regeln[f"{nz},{na}"] = [int(a) for a in pol]
        J_tab.append(zeile)
    return {"J": rund(J_tab), "regeln": regeln}


def stufe_lang():
    st = w.wagen()
    j_stern = q.j_stern_sim(st)
    konfs = [dict(n_z=nz, n_a=na, lauf=l) for nz, na in C.LANG_ZELLEN for l in range(C.LANG_LAEUFE)]
    R, erg = q.lerne(st, konfs, C.LANG_MARKEN, C.SEED_MESSEN)
    werte, _ = werte_je_marke(st, R, erg, C.LANG_MARKEN, j_stern)
    return {str(m): rund(werte[m].reshape(len(C.LANG_ZELLEN), C.LANG_LAEUFE)) for m in C.LANG_MARKEN}


def stufe_entwurf():
    """Für jede Kombination (A, L, Störung) die fünf Stufenzahlen bei n_z = 13."""
    aus = {}
    for s in C.ENTWURF_S:
        st = w.wagen(s=s)
        j_stern = q.j_stern_sim(st)
        for A in C.ENTWURF_A:
            for L in C.ENTWURF_L:
                konfs = [dict(n_z=C.ENTWURF_N_Z, n_a=na, A=A, L=L, lauf=l) for na in C.N_A for l in range(C.ENTWURF_LAEUFE)]
                R, erg = q.lerne(st, konfs, C.ENTWURF_MARKEN, C.SEED_MESSEN)
                werte, _ = werte_je_marke(st, R, erg, C.ENTWURF_MARKEN, j_stern)
                aus[entwurf_schluessel(A, L, s)] = {str(m): rund(werte[m].reshape(len(C.N_A), C.ENTWURF_LAEUFE)) for m in C.ENTWURF_MARKEN}
                print(f"  Entwurf A={A} L={L} s={s}", flush=True)
    return aus


def entwurf_schluessel(A, L, s) -> str:
    return f"{A:g},{L:g},{s:g}"


def stufe_doppel():
    """Zwei Wagen: eine gemeinsame Tabelle gegen zwei getrennte Tabellen (beide auf demselben Zwei-Wagen-System bewertet)."""
    st2, st1 = w.doppelwagen(), w.wagen()
    j2, j1 = q.j_stern_sim(st2), q.j_stern_sim(st1)
    zellen, L = C.DOPPEL_ZELLEN, C.DOPPEL_LAEUFE
    konfs = [dict(n_z=nz, n_a=na, lauf=l) for nz, na in zellen for l in range(L)]
    R2, erg2 = q.lerne(st2, konfs, C.DOPPEL_MARKEN, C.SEED_MESSEN)
    konfs1 = [dict(n_z=nz, n_a=na, lauf=l) for nz, na in zellen for l in range(2 * L)]
    R1, erg1 = q.lerne(st1, konfs1, C.DOPPEL_MARKEN, C.SEED_MESSEN)
    aus = {"j_stern": round(float(j2), 7)}
    for marke in C.DOPPEL_MARKEN:
        Q, N = erg2[marke]
        J, weg = q.bewerte(R2, q.regel_aus(Q, N), st2)
        gemeinsam = q.verhaeltnis(J, weg, j2).reshape(len(zellen), L)
        besucht = q.besucht(R2, N)[0].reshape(len(zellen), L).mean(axis=1)

        Q1, N1 = erg1[marke]
        pol1 = q.regel_aus(Q1, N1)
        J1, weg1 = q.bewerte(R1, pol1, st1)
        einzeln = q.verhaeltnis(J1, weg1, j1).reshape(len(zellen), 2 * L)
        bes1 = q.besucht(R1, N1)[0].reshape(len(zellen), 2 * L).mean(axis=1)
        kombi = np.zeros(int(R2.S.sum()), dtype=np.int64)
        for c, (nz, na) in enumerate(zellen):
            for l in range(L):
                k1, k2 = c * 2 * L + 2 * l, c * 2 * L + 2 * l + 1
                a = q.kombiniere(pol1[R1.off[k1]:R1.off[k1] + nz ** 2], pol1[R1.off[k2]:R1.off[k2] + nz ** 2], nz, na)
                kombi[R2.off[c * L + l]:R2.off[c * L + l] + R2.S[c * L + l]] = a
        J, weg = q.bewerte(R2, kombi, st2)
        getrennt = q.verhaeltnis(J, weg, j2).reshape(len(zellen), L)
        aus[str(marke)] = {"gemeinsam": rund(gemeinsam), "getrennt": rund(getrennt), "ein_wagen": rund(einzeln),
                           "besucht_gemeinsam": rund(besucht, 4), "besucht_getrennt": rund(bes1, 4)}
    return aus


def stufe_linear():
    st = w.wagen()
    K0 = C.LINEAR_START * w.riccati(st)[1]
    fn = {"reinforce": v.reinforce, "kritiker": v.kritiker_regel}
    aus = {}
    for name, je_budget in C.LINEAR.items():
        for budget, cfg in je_budget.items():
            K = fn[name](st, K0, [budget], np.arange(C.LAEUFE), C.SEED_MESSEN, **cfg)[budget]
            aus.setdefault(name, {})[str(budget)] = rund(v.kosten_verhaeltnis(st, K))
    return aus


STUFEN = {"abstimmung": stufe_abstimmung, "haupt": stufe_haupt, "beste": stufe_beste, "lang": stufe_lang,
          "entwurf": stufe_entwurf, "doppel": stufe_doppel, "linear": stufe_linear}


def vergleiche(alt, neu, pfad, rel, abw):
    """Liste der Abweichungen zwischen zwei JSON-Strukturen (Zahlen mit relativer Toleranz, None muss None bleiben)."""
    if isinstance(alt, dict) or isinstance(neu, dict):
        if not isinstance(alt, dict) or not isinstance(neu, dict) or set(alt) != set(neu):
            abw.append(f"{pfad}: Schlüssel verschieden")
            return
        for k in alt:
            vergleiche(alt[k], neu[k], f"{pfad}/{k}", rel, abw)
    elif isinstance(alt, list) or isinstance(neu, list):
        if not isinstance(alt, list) or not isinstance(neu, list) or len(alt) != len(neu):
            abw.append(f"{pfad}: Länge verschieden")
            return
        for i, (a, b) in enumerate(zip(alt, neu)):
            vergleiche(a, b, f"{pfad}[{i}]", rel, abw)
    elif isinstance(alt, (int, float)) and isinstance(neu, (int, float)):
        if abs(alt - neu) > rel * max(1.0, abs(alt)):
            abw.append(f"{pfad}: {alt} gegen {neu}")
    elif alt != neu:
        abw.append(f"{pfad}: {alt} gegen {neu}")


def laden() -> dict:
    return json.loads(ZIEL.read_text(encoding="utf-8")) if ZIEL.exists() else {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stufe", choices=list(STUFEN))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    namen = [a.stufe] if a.stufe else list(STUFEN)
    if a.check:
        alt = laden()
        abw = []
        for n in namen:
            t = time.time()
            neu = json.loads(json.dumps(STUFEN[n]()))
            print(f"{n}: {time.time() - t:.0f} s", flush=True)
            vergleiche(alt.get(n), neu, n, 0.03 if n == "beste" else 1e-3, abw)
        for z in abw[:40]:
            print(z)
        print(f"GESAMT: {len(namen)} Stufen geprüft, {len(abw)} Abweichungen")
        sys.exit(1 if abw else 0)
    for n in namen:
        t = time.time()
        ergebnis = STUFEN[n]()
        daten = laden()
        daten[n] = json.loads(json.dumps(ergebnis))
        ZIEL.write_text(json.dumps(daten, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"{n}: {time.time() - t:.0f} s geschrieben", flush=True)
    print("FERTIG")


if __name__ == "__main__":
    main()
