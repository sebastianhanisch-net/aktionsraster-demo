"""Kennzahlen, Verdikte und der Live-Lauf. Vorgerechnetes kommt aus `akr_daten.json` (Erzeuger: tools/akr_erzeugen.py)."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import akr_constants as C
import akr_live
import akr_q as q
import akr_verfahren as v
import akr_welt as w

DATEI = Path(__file__).resolve().parent / "akr_daten.json"


@lru_cache(maxsize=1)
def daten() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def j_stern(strecke_s: float = C.STOERUNG) -> float:
    """Simulierte Kosten der besten linearen Regel am Wagen (Nenner aller Verhältnisse)."""
    return q.j_stern_sim(w.wagen(s=strecke_s))


@lru_cache(maxsize=1)
def beste_lineare_regel() -> tuple:
    """Die zwei Gewichte der besten Regel u = -(K1*Ort + K2*Geschwindigkeit)."""
    K = w.riccati(w.wagen())[1]
    return float(K[0, 0]), float(K[0, 1])


# ------------------------------------------------------------------ Formatieren

def komma(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def ganz(n: int) -> str:
    """Ganze Zahl mit schmalem Tausendertrenner (Leerzeichen)."""
    return f"{int(n):,}".replace(",", " ")


def jtext(x) -> str:
    """J/J* als Text; None oder unendlich heißt instabil."""
    if x is None or not np.isfinite(x):
        return "instabil"
    if x >= 100:
        return f"{x:.0f}"
    return komma(float(x), 2)


def feld(werte) -> np.ndarray:
    """Werte aus der Datei als Zahlen; None (dort für instabil) wird unendlich."""
    a = np.array(werte, dtype=float)          # None wird beim Umwandeln zu nan
    return np.where(np.isnan(a), np.inf, a)


def kennzahlen(werte) -> dict:
    return v.kennzahlen(feld(werte))


# ------------------------------------------------------------------ Vorgerechnete Reihen

def haupt_werte(nz: int, na: int, marke: int) -> np.ndarray:
    d = daten()["haupt"]["werte"][str(marke)]
    return feld(d[C.N_Z.index(nz)][C.N_A.index(na)])


def haupt_reihe(nz: int, marke: int) -> list:
    """Je Stufenzahl Median, 90-%-Wert und Anteil instabiler Läufe (32 Läufe)."""
    return [dict(na=na, **v.kennzahlen(haupt_werte(nz, na, marke))) for na in C.N_A]


def raster_j(nz: int, na: int) -> float:
    """J/J* der besten gefundenen Regel auf diesem Raster (ohne Lernen)."""
    x = daten()["beste"]["J"][C.N_Z.index(nz)][C.N_A.index(na)]
    return np.inf if x is None else float(x)


def raster_regel(nz: int, na: int) -> np.ndarray:
    return np.array(daten()["beste"]["regeln"][f"{nz},{na}"], dtype=np.int64)


def beste_stufenzahl(reihe: list) -> int:
    """Stufenzahl mit dem kleinsten Median (None, wenn alle instabil)."""
    med = [z["median"] for z in reihe]
    if not np.isfinite(med).any():
        return None
    return reihe[int(np.argmin(med))]["na"]


def entwurf_reihe(A: float, L: float, s: float, marke: int) -> list:
    d = daten()["entwurf"][f"{A:g},{L:g},{s:g}"][str(marke)]
    return [dict(na=na, **v.kennzahlen(feld(d[i]))) for i, na in enumerate(C.N_A)]


def doppel(zelle: str, marke: int) -> dict:
    """Werte (je 8 Läufe), besuchter Anteil und Tabellengrößen für eine Zelle 'n_z,n_a' des Zwei-Wagen-Experiments."""
    nz, na = (int(x) for x in zelle.split(","))
    i = list(C.DOPPEL_ZELLEN).index((nz, na))
    d = daten()["doppel"][str(marke)]
    return dict(nz=nz, na=na, gemeinsam=feld(d["gemeinsam"][i]), getrennt=feld(d["getrennt"][i]), ein_wagen=feld(d["ein_wagen"][i]),
                besucht_gemeinsam=d["besucht_gemeinsam"][i], besucht_getrennt=d["besucht_getrennt"][i],
                groesse_gemeinsam=nz ** 4 * na ** 2, groesse_getrennt=2 * nz ** 2 * na)


def linear_median(name: str, budget: int = 16_000) -> float:
    return v.kennzahlen(feld(daten()["linear"][name][str(budget)]))["median"]


def linear_start() -> float:
    """J/J* der Startregel der linearen Verfahren (LINEAR_START mal beste Regel), aus der Formel."""
    st = w.wagen()
    return float(v.kosten_verhaeltnis(st, np.array([C.LINEAR_START * w.riccati(st)[1]]))[0])


def stufenzahl_lage() -> dict:
    """Über alle Raster und Budgets: wie oft liegt die beste Stufenzahl innen, am feinen oder groben Rand, oder ist alles instabil?"""
    zaehl = {"innen": 0, "fein": 0, "grob": 0, "instabil": 0}
    for nz in C.N_Z:
        for marke in C.MARKEN:
            na = beste_stufenzahl(haupt_reihe(nz, marke))
            if na is None:
                zaehl["instabil"] += 1
            elif na == C.N_A[-1]:
                zaehl["fein"] += 1
            elif na == C.N_A[0]:
                zaehl["grob"] += 1
            else:
                zaehl["innen"] += 1
    return zaehl


def entwurf_zaehlung(marke: int = 50_000) -> dict:
    """Wie oft ist unter den 27 Entwürfen (A, L, Störung) je Stufenzahl diese die beste (Median)? Schlüssel None: alles instabil."""
    zaehl = {}
    for s in C.ENTWURF_S:
        for A in C.ENTWURF_A:
            for L in C.ENTWURF_L:
                na = beste_stufenzahl(entwurf_reihe(A, L, s, marke))
                zaehl[na] = zaehl.get(na, 0) + 1
    return zaehl


def lernluecke() -> list:
    """Nach 200 000 und 1 000 000 Schritten (Median über 8 Läufe) gegen die beste gefundene Rasterregel."""
    aus = []
    for i, (nz, na) in enumerate(C.LANG_ZELLEN):
        zeile = dict(nz=nz, na=na, raster=raster_j(nz, na) if nz in C.N_Z and na in C.N_A else None)
        for marke in C.LANG_MARKEN:
            zeile[marke] = v.kennzahlen(feld(daten()["lang"][str(marke)][i]))["median"]
        aus.append(zeile)
    return aus


# ------------------------------------------------------------------ Live-Lauf

def marken_bis(schritte: int) -> list:
    return [m for m in C.ZWISCHENSTAENDE if m < schritte] + [schritte]


def regelfeld(nz: int, na: int, aktion_je_zelle, besucht_je_zelle=None) -> np.ndarray:
    """Beschleunigung je Zelle als Feld (Zeile = Geschwindigkeit, Spalte = Ort); unbesuchte Zellen nan."""
    u = q.stufen(na, C.A_STUFEN)[np.asarray(aktion_je_zelle)]
    if besucht_je_zelle is not None:
        u = np.where(np.asarray(besucht_je_zelle), u, np.nan)
    return u.reshape(nz, nz)


def lauf(nz: int, na: int, schritte: int, seed: int) -> dict:
    """Ein Lauf live: Stände an den Marken, J/J* jedes Standes und Anteil besuchter Einträge (Zelle, Stufe)."""
    marken = marken_bis(schritte)
    erg = akr_live.lerne_live(nz, na, 0, seed, marken, A=C.A_STUFEN, L=C.L_RASTER, eps=C.EPS, gamma=C.GAMMA, T=C.T_EPISODE, s=C.STOERUNG)
    st = w.wagen()
    R = q.Raster(st, [dict(n_z=nz, n_a=na)] * len(marken))
    regeln = np.concatenate([q.regel_aus(*erg[m]) for m in marken])
    J, weg = q.bewerte(R, regeln, st)
    werte = q.verhaeltnis(J, weg, j_stern())
    zeilen = []
    for i, m in enumerate(marken):
        Q, N = erg[m]
        zeilen.append(dict(schritte=m, j=float(werte[i]), feld=regelfeld(nz, na, q.regel_aus(Q, N), N.sum(axis=1) > 0),
                           besucht=float(np.mean(N > 0))))
    return dict(nz=nz, na=na, schritte=schritte, seed=seed, stände=zeilen, j=zeilen[-1]["j"], besucht=zeilen[-1]["besucht"],
                raster=raster_j(nz, na), eintraege=nz * nz * na)


# ------------------------------------------------------------------ Verdikte (reine Funktionen: (Art, Text))

def verdict_lernen(j_gelernt: float, j_raster: float) -> tuple:
    """Was der eine Live-Lauf zeigt, gemessen an der besten gefundenen Regel auf demselben Raster."""
    r = jtext(j_raster)
    if not np.isfinite(j_gelernt):
        return "error", (f"**Instabil:** Mit der gelernten Tabelle läuft der Wagen in mehr als 1 % der 200 Bewertungsläufe weg. "
                         f"Die beste gefundene Regel auf demselben Raster liegt bei J/J* = {r}.")
    g = jtext(j_gelernt)
    if not np.isfinite(j_raster) or j_raster > C.RASTER_ZU_GROB:
        return "warning", (f"**Raster zu grob:** Schon die beste gefundene Regel auf diesem Raster liegt bei J/J* = {r} "
                           f"(Schwelle {komma(C.RASTER_ZU_GROB, 2)}). Die gelernte Tabelle liegt bei {g}.")
    if j_gelernt > C.DATEN_REICHEN_NICHT * j_raster:
        return "warning", (f"**Noch weit von der Rasterregel:** Die gelernte Tabelle liegt bei J/J* = {g}, die beste gefundene Regel auf demselben Raster "
                           f"bei {r}. Das sind mehr als 25 % Abstand.")
    return "success", (f"**Trägt auf diesem Raster:** Die gelernte Tabelle liegt bei J/J* = {g}, die beste gefundene Regel auf demselben Raster bei {r}. "
                       f"Die beste Regel ohne Stufen hätte 1,00.")


def verdict_stufenzahl(mediane: list, stufen: tuple = C.N_A) -> tuple:
    """Lage der besten Stufenzahl unter den gemessenen (Median über die Läufe)."""
    med = np.asarray(mediane, dtype=float)
    if not np.isfinite(med).any():
        return "error", "**Alles instabil:** Bei keiner der gemessenen Stufenzahlen ist der Median stabil."
    i = int(np.argmin(med))
    a, j = stufen[i], med[i]
    rest = [(med[k], stufen[k]) for k in range(len(med)) if k != i]
    zweit, z_a = min(rest)
    if np.isfinite(zweit) and zweit <= C.NAH * j:
        return "info", (f"**Nachbarn gleich:** {a} Stufen (J/J* {jtext(j)}) und {z_a} Stufen ({jtext(zweit)}) liegen höchstens 5 % auseinander.")
    if i == len(med) - 1:
        return "info", (f"**Feinste vorn (Rand):** {a} Stufen liegen vorn (J/J* {jtext(j)}). Ob noch feiner besser wäre, ist nicht gemessen.")
    if i == 0:
        return "warning", f"**Gröbste vorn (Rand):** {a} Stufen liegen vorn (J/J* {jtext(j)})."
    def nachbar(k: int, verb: str) -> str:
        if np.isfinite(med[k]):
            return f"mit {stufen[k]} Stufen {verb}{jtext(med[k])}"
        return f"mit {stufen[k]} Stufen ist der Median instabil"

    zweiter_verb = "" if np.isfinite(med[i - 1]) else "sind es "
    return "success", (f"**Optimum innen:** Unter den gemessenen Stufenzahlen liegen {a} Stufen vorn (J/J* {jtext(j)}); "
                       f"{nachbar(i - 1, 'sind es ')}, {nachbar(i + 1, zweiter_verb)}.")


def verdict_zwei(modus: str, gemeinsam: np.ndarray, getrennt: np.ndarray, ein_wagen: np.ndarray) -> tuple:
    """Zwei Stellgrößen: gemeinsame Tabelle gegen zwei getrennte (beide auf demselben Zwei-Wagen-System bewertet)."""
    werte = gemeinsam if modus == "gemeinsam" else getrennt
    n = len(werte)
    k = int(np.sum(~np.isfinite(werte)))
    z = v.kennzahlen(werte)
    if modus == "gemeinsam":
        if k == n:
            return "error", f"**Gemeinsame Tabelle instabil:** Alle {n} Läufe laufen weg."
        if k > 0:
            return "warning", f"**Teils instabil:** {k} von {n} Läufen laufen weg; Median J/J* {jtext(z['median'])}."
        return "info", (f"**Gemeinsam stabil:** Median J/J* {jtext(z['median'])}; getrennte Tabellen kommen auf {jtext(v.kennzahlen(getrennt)['median'])}.")
    if k > 0:
        k1 = int(np.sum(~np.isfinite(ein_wagen)))
        return "warning", (f"**Auch getrennt instabil:** {k} von {n} Läufen laufen weg. Schon mit einem einzelnen Wagen lernt die Tabelle auf diesem Raster nicht verlässlich: "
                           f"Er läuft in {k1} von {len(ein_wagen)} Läufen weg (Median {jtext(v.kennzahlen(ein_wagen)['median'])}).")
    einzel = v.kennzahlen(ein_wagen)["median"]
    if np.isfinite(einzel) and abs(z["median"] / einzel - 1) <= 0.1:
        return "success", (f"**Getrennt wie ein Wagen:** Median J/J* {jtext(z['median'])}, ein einzelner Wagen {jtext(einzel)}. "
                           "Das geht nur, weil die beiden Wagen sich nicht beeinflussen und man das schon weiß.")
    return "info", f"**Getrennt stabil:** Median J/J* {jtext(z['median'])}, ein einzelner Wagen {jtext(einzel)}."


def verdict_entwurf(mediane: list, basis_mediane: list, ist_basis: bool, stufen: tuple = C.N_A) -> tuple:
    """Gegenprobe: Bleibt die beste Stufenzahl, wenn der Raster-Entwurf sich ändert?"""
    med = np.asarray(mediane, dtype=float)
    basis = np.asarray(basis_mediane, dtype=float)
    if not np.isfinite(med).any() or med.min() > C.ENTWURF_UNBRAUCHBAR:
        bester = ("im Median sind alle instabil" if not np.isfinite(med).any()
                  else f"die beste, {stufen[int(np.argmin(med))]} Stufen, erreicht im Median J/J* {jtext(med.min())}")
        return "error", (f"**Entwurf unbrauchbar:** Mit keiner Stufenzahl kommt die Tabelle im Median auf höchstens J/J* "
                         f"{komma(C.ENTWURF_UNBRAUCHBAR, 0)} ({bester}).")
    i, b = int(np.argmin(med)), int(np.argmin(basis))
    if ist_basis:
        return "info", f"**Grundfall:** Vorn liegen {stufen[i]} Stufen (J/J* {jtext(med[i])}). Ändern Sie die Regler links."
    if med[b] <= C.NAH * med[i]:
        return "success", (f"**Die Stufenzahl bleibt:** {stufen[b]} Stufen wie im Grundfall liegen auch hier vorn oder höchstens 5 % dahinter "
                           f"(J/J* {jtext(med[b])}, bestes {jtext(med[i])}).")
    return "warning", (f"**Die beste Stufenzahl verschiebt sich:** Hier liegen {stufen[i]} Stufen vorn (J/J* {jtext(med[i])}), "
                       f"nicht {stufen[b]} wie im Grundfall ({jtext(med[b])}).")
