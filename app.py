"""Stufen statt Zahl – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Die Stellgröße ist eine Zahl. Q-Learning braucht aber endlich viele Aktionen: Hier werden nur wenige Stufen erlaubt und eine Tabelle über
Zustandszellen gelernt. Gemessen wird gegen die Regel, die man bei bekannter Strecke ausrechnen kann. Ein einzelner Lauf wird live gerechnet,
die Reihen über viele Läufe liegen vorgerechnet in `akr_daten.json` (Neuberechnung: `tools/akr_erzeugen.py`).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import akr_constants as C
import akr_evaluation as ev
from akr_evaluation import ganz, jtext, komma
from akr_layout import dunkles_design, kopf_css
from akr_pdf_export import bericht
from akr_presets import (ZELLEN, init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params)
from akr_visualization import figur_doppel, figur_entwurf, figur_regel, figur_stufen, figur_verlauf

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Stufen statt Zahl – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=24)
def _lauf(nz, na, schritte, seed):
    return ev.lauf(nz, na, schritte, seed)


def _zelle_text(zelle):
    nz, na = zelle.split(",")
    return f"{nz} Zellen je Größe, {na} Stufen je Stellgröße"


st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🪜 Stufen statt Zahl")

st.markdown(
    """
Ein Wagen soll auf einem Punkt stehen bleiben. Gesteuert wird er mit einer **Beschleunigung**, und die kann jede Zahl sein: eine **stetige Aktion**. Tabellenverfahren wie
**Q-Learning** brauchen aber endlich viele Aktionen. Der naheliegende Ausweg: Man erlaubt nur wenige **Stufen**. Diese Demo misst, wie gut das geht, gemessen an der Regel, die man bei
**bekannter** Strecke ausrechnen kann.

Weiter unten: **Was lernt die Tabelle?**, **Wandert die beste Stufenzahl?**, **Zwei Stellgrößen**, **Hängt es am Raster-Entwurf?**, **Wo die Annahmen enden** und die
**Mathematische Formulierung**.
"""
)

K1, K2 = ev.beste_lineare_regel()
with st.expander("So funktioniert Stufen statt Zahl", expanded=True):
    st.markdown(
        f"""
1. **Aufgabe.** Der **Zustand** sind Ort und Geschwindigkeit des Wagens, die **stetige Aktion** ist die Beschleunigung u. Eine kleine zufällige Störung wirkt mit. Jeder Schritt kostet
Ort² + Geschwindigkeit² + u². Gesucht ist, im Mittel wenig zu bezahlen.
2. **Regel und Gewicht.** Eine **Regel** sagt für jeden Zustand, welche Beschleunigung man wählt. Die beste Regel ist hier eine Formel mit zwei Zahlen, den **Gewichten**:
u = −({komma(K1, 3)} · Ort + {komma(K2, 3)} · Geschwindigkeit). Ausrechnen kann man sie nur, weil man die Strecke kennt.
3. **J/J\\*.** Mittlere Kosten je Schritt einer Regel geteilt durch die der besten Regel, beide mit denselben Störungen simuliert (200 Läufe zu 500 Schritten, die ersten 100 nicht gezählt).
1,00 ist perfekt, 2,00 doppelt so teuer. **instabil** heißt: In mehr als 1 % der 200 Läufe läuft der Wagen weg (|x| über 10 in den letzten 100 Schritten).
4. **Raster und Stufen.** Ort und Geschwindigkeit werden je in **n_z Zellen** zwischen −{komma(C.L_RASTER, 1)} und {komma(C.L_RASTER, 1)} geteilt (außerhalb zählt die Randzelle), die
Beschleunigung in **n_a Stufen** zwischen −{komma(C.A_STUFEN, 0)} und {komma(C.A_STUFEN, 0)}. Die Tabelle hat n_z² · n_a Einträge.
5. **Q-Learning.** Jeder Eintrag schätzt die künftigen Kosten (Abzinsung {komma(C.GAMMA, 1)}). Nach jedem Schritt: Q ← Q + (1/N) · (Kosten + {komma(C.GAMMA, 1)} · kleinstes Q der neuen Zelle − Q),
N = Zahl der Besuche des Eintrags. Am Anfang ist jedes Q = 0. In {int(100 * C.EPS)} % der Schritte wird eine Zufallsstufe gewählt. Alle {C.T_EPISODE} Schritte beginnt der Wagen neu.
6. **Gelernte Regel.** In jeder Zelle die besuchte Stufe mit dem kleinsten Q; in nie besuchten Zellen die Beschleunigung 0.
        """
    )

with st.expander("Von Hand: wie grob sind die Stufen?"):
    st.markdown(
        """
**Ein Schritt am einfachsten Fall** (eine Abweichung x, x' = x + u, Kosten x² + u²): Bei x = 1 ist die beste stetige Aktion **−0,618**. Mit **5 Stufen** zwischen −2 und 2 ist die nächste Stufe
−1 (Abstand 0,382). Der Aufpreis für diesen einen Schritt ist (1 + 1,618) · 0,382² = **0,382**. Mit **9 Stufen** ist die nächste Stufe −0,5 (Abstand 0,118), der Aufpreis **0,036**. Die 1,618 ist
der Wert der künftigen Kosten je x²: der goldene Schnitt.

**Ein Q-Schritt am Wagen:** Ort 1,2, Geschwindigkeit 0, Beschleunigung −2: Kosten 1,44 + 0 + 4 = **5,44**. Beim ersten Besuch ist N = 1, also Q = 5,44 + 0,9 · kleinstes Q der neuen Zelle. Ist dort noch eine Stufe unversucht (Q = 0), bleibt Q = 5,44.

**Tabellengröße:** ein Wagen mit 7 Zellen je Größe und 7 Stufen: 7² · 7 = **343** Einträge. Zwei Wagen in einer Tabelle: 7⁴ · 7² = **117 649** Einträge.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Die Tabelle (ein Lauf)")
    nz = st.select_slider("Zellen je Zustandsgröße n_z", options=C.N_Z, key="nz_wahl", help="Wie fein Ort und Geschwindigkeit geteilt werden.")
    na = st.select_slider("Stufen der Beschleunigung n_a", options=C.N_A, key="na_wahl", help="Wie viele Beschleunigungen zwischen −2 und 2 erlaubt sind.")
    schritte = st.select_slider("Schritte in der Umgebung", options=C.SCHRITTE_LIVE, key="schritte_wahl", format_func=ganz,
                                help="So viele Schritte erlebt der Lerner. Mehr wird live nicht gerechnet; die vorgerechneten Reihen unten gehen bis 1 000 000.")
    seed = st.number_input("Zufalls-Seed des Laufs", 0, C.SEED_MAX, key="seed_input", step=1,
                           help="Bestimmt Störungen, Zufallsaktionen und Startzustände dieses einen Laufs.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

    st.header("⚙️ Stufenzahl (viele Läufe)")
    nz2 = st.select_slider("Zellen je Zustandsgröße", options=C.N_Z, key="nz2_wahl", help="Nur für das Experiment zur Stufenzahl.")
    schritte2 = st.select_slider("Schritte", options=C.MARKEN, key="schritte2_wahl", format_func=ganz, help="Nur für das Experiment zur Stufenzahl.")

    st.header("⚙️ Zwei Stellgrößen")
    zelle = st.selectbox("Raster je Wagen", options=ZELLEN, key="zelle_wahl", format_func=_zelle_text, help="Nur für das Zwei-Wagen-Experiment.")
    schritte3 = st.select_slider("Schritte je Lauf", options=C.DOPPEL_MARKEN, key="schritte3_wahl", format_func=ganz)
    modus = st.radio("Tabellen", options=C.DOPPEL_MODI, key="modus_wahl",
                     format_func=lambda m: "eine gemeinsame" if m == "gemeinsam" else "zwei getrennte (eine je Wagen)")

    st.header("⚙️ Raster-Entwurf (13 Zellen)")
    a_w = st.select_slider("Stufenbereich A (Beschleunigung in [−A, A])", options=C.ENTWURF_A, key="a_wahl", format_func=lambda x: komma(x, 0))
    l_w = st.select_slider("Rasterbreite L (Zustand in [−L, L])", options=C.ENTWURF_L, key="l_wahl", format_func=lambda x: komma(x, 1))
    s_w = st.select_slider("Streuung der Störung", options=C.ENTWURF_S, key="s_wahl", format_func=lambda x: komma(x, 2))

sync_query_params({"nz_wahl": int(nz), "na_wahl": int(na), "schritte_wahl": int(schritte), "seed_input": int(seed), "nz2_wahl": int(nz2),
                   "schritte2_wahl": int(schritte2), "zelle_wahl": zelle, "schritte3_wahl": int(schritte3), "modus_wahl": modus,
                   "a_wahl": float(a_w), "l_wahl": float(l_w), "s_wahl": float(s_w)})

r = _lauf(int(nz), int(na), int(schritte), int(seed))

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric("J/J* der gelernten Tabelle", jtext(r["j"]), delta=f"nach {ganz(schritte)} Schritten", delta_color="off")
m2.metric("J/J* der besten gefundenen Rasterregel", jtext(r["raster"]), delta="ohne Lernen, gleiches Raster", delta_color="off")
m3.metric("Besuchte Einträge", f"{komma(100 * r['besucht'], 0)} %", delta=f"von {ganz(r['eintraege'])} (Zelle, Stufe)", delta_color="off")
st.caption(
    f"Ein Lauf mit {nz} Zellen je Größe, {na} Stufen, {ganz(schritte)} Schritten und Zufalls-Seed {seed}. **J/J\\*** = 1,00 wäre so gut wie die beste Regel. "
    "Die „beste gefundene Rasterregel“ entsteht ohne Lernen aus dem bekannten Modell; sie ist die beste, die die Suche fand, kein bewiesenes Optimum."
)

st.markdown("## ❓ Kernfrage: Reicht Q-Learning auf diesen Stufen?")
art, text = ev.verdict_lernen(r["j"], r["raster"])
getattr(st, art)(text)
st.caption(
    f"Die Schwellen sind gesetzt, nicht hergeleitet: „Raster zu grob“ ab J/J* über {komma(C.RASTER_ZU_GROB, 1)} der Rasterregel, „Noch weit von der Rasterregel“ bei mehr als "
    f"{int(round(100 * (C.DATEN_REICHEN_NICHT - 1)))} % Abstand zur Rasterregel. Ein einzelner Lauf kann Glück oder Pech haben: Die Reihen unten nehmen 32 Läufe."
)

zeilen_pdf = [("Zellen je Zustandsgröße", str(nz)), ("Stufen", str(na)), ("Schritte", ganz(schritte)), ("Zufalls-Seed", str(seed)),
              ("J/J* gelernt", jtext(r["j"])), ("J/J* beste gefundene Rasterregel", jtext(r["raster"])), ("Besuchte Einträge", f"{komma(100 * r['besucht'], 0)} %")]
schluessel_pdf = (nz, na, schritte, seed)
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    st.session_state["pdf"] = (bericht("Stufen statt Zahl", zeilen_pdf, [ev.verdict_lernen(r["j"], r["raster"])[1]]), schluessel_pdf)
if st.session_state.get("pdf", (None, None))[1] == schluessel_pdf:
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="stufen-statt-zahl.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")

# --- Experiment 1: Was lernt die Tabelle? -------------------------------------------------------------------------------------------------

st.subheader("🔬 Was lernt die Tabelle?")
st.caption("Regler links: Zellen n_z, Stufen n_a, Schritte (und Zufalls-Seed). Hier wächst die Tabelle eines Laufs.")
marken = [s["schritte"] for s in r["stände"]]
stand_wahl = st.select_slider("Stand der Tabelle nach … Schritten", options=marken, value=marken[-1], format_func=ganz, key=f"stand_{schritte}")
stand = r["stände"][marken.index(stand_wahl)]
c1, c2 = st.columns(2)
with c1:
    st.markdown(f"**Gelernte Regel** nach {ganz(stand_wahl)} Schritten (J/J* {jtext(stand['j'])})")
    st.plotly_chart(figur_regel(stand["feld"]), width="stretch", key="bild_gelernt")
with c2:
    st.markdown(f"**Beste gefundene Regel auf demselben Raster** (J/J* {jtext(r['raster'])})")
    st.plotly_chart(figur_regel(ev.regelfeld(int(nz), int(na), ev.raster_regel(int(nz), int(na))), False), width="stretch", key="bild_raster")
st.caption(
    "Farbe = gewählte Beschleunigung je Zelle (rot: positiv, blau: negativ), grau = nie besucht. Rechts: dieselbe Zellenteilung, "
    f"aber aus dem bekannten Modell statt aus Schritten bestimmt. Besucht sind nach {ganz(stand_wahl)} Schritten {komma(100 * stand['besucht'], 0)} % der {ganz(r['eintraege'])} Einträge."
)
st.plotly_chart(figur_verlauf(marken, [s["j"] for s in r["stände"]], r["raster"]), width="stretch", key="bild_verlauf")
st.markdown(
    f"**Zum Vergleich, die Aktion direkt als Zahl:** Eine Regel mit zwei Gewichten statt einer Tabelle, gelernt aus 16 000 Schritten, kommt im Median über 32 Läufe auf J/J* "
    f"**{komma(ev.linear_median('reinforce'), 3)}** (Würfeln der Aktion) bzw. **{komma(ev.linear_median('kritiker'), 3)}** (Kritiker), Zufalls-Seed {C.SEED_MESSEN}, hier aus der Formel statt "
    "simuliert. Das ist kein fairer Vergleich im Vorwissen: Die Form der Regel (zwei Gewichte) ist vorgegeben, sie passt bei dieser Strecke genau. "
    f"Außerdem wird beim {komma(C.LINEAR_START, 1)}-Fachen der besten Regel gestartet (J/J* {jtext(ev.linear_start())}); die Tabelle startet ohne dieses Wissen. Wie man eine Zahl direkt lernt, zeigt die "
    "nächste Demo der Reihe, „Die Zahl direkt lernen“."
)

st.markdown("---")

# --- Experiment 2: Stufenzahl ----------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wandert die beste Stufenzahl?")
st.caption(
    f"Regler links unter „Stufenzahl“: Zellen und Schritte. Je Stufenzahl {C.LAEUFE} Läufe (Zufalls-Seed {C.SEED_MESSEN}), vorgerechnet. "
    f"Gemessen sind nur 3, 5, 9, 15 und 31 Stufen."
)
reihe = ev.haupt_reihe(int(nz2), int(schritte2))
art, text = ev.verdict_stufenzahl([z["median"] for z in reihe])
getattr(st, art)(text)
st.plotly_chart(figur_stufen(reihe), width="stretch", key="bild_stufen")
st.caption("Instabile Läufe von 32 je Stufenzahl: " + ", ".join(f"{z['na']} Stufen: {int(round(z['instabil'] * C.LAEUFE))}" for z in reihe) + ".")
lage = ev.stufenzahl_lage()
st.markdown(
    f"**Über alle 20 Kombinationen aus Raster und Budget** ({len(C.N_Z)} Raster × {len(C.MARKEN)} Budgets) liegt die beste Stufenzahl (Median) "
    f"**{lage['innen']}-mal** mitten im Bereich, **{lage['fein']}-mal** bei 31 (feinste), **{lage['grob']}-mal** bei 3 und **{lage['instabil']}-mal** ist jede instabil (Zufalls-Seed {C.SEED_MESSEN}; bei 10 000 Schritten hängt die beste Zahl am Seed). "
    "Zu wenige Stufen regeln grob (das zeigt die Rasterregel ohne Lernen weiter unten). Warum zu viele bei knappen Daten schaden, ist eine Deutung: Die Schritte verteilen sich auf so viele "
    "Einträge, dass jeder zu selten besucht wird. Ob der Start mit Q = 0, der jede Stufe erst ausprobieren lässt, dabei mitwirkt, ist offen: "
    "Eine Probe mit Start Q = 10 fällt je nach Zufalls-Seed besser oder schlechter aus."
)
with st.expander("Beste Stufenzahl je Raster und Budget (Median J/J*)"):
    tab = []
    for n_z in C.N_Z:
        zeile = {"Zellen je Größe": str(n_z)}
        for marke in C.MARKEN:
            werte = ev.haupt_reihe(n_z, marke)
            best = ev.beste_stufenzahl(werte)
            zeile[f"{ganz(marke)} Schritte"] = "alles instabil" if best is None else f"{best} Stufen ({jtext(min(z['median'] for z in werte))})"
        tab.append(zeile)
    st.table(tab)
with st.expander("Ohne Lernen: was das Raster (Zellen und Stufen) kostet, und was das Lernen auch nach 1 000 000 Schritten nicht aufholt"):
    st.markdown("**Beste gefundene Rasterregel** (J/J*, aus dem bekannten Modell; die beste, die die Suche fand, kein bewiesenes Optimum):")
    st.table([{"Zellen je Größe": str(n_z), **{f"{n_a} Stufen": jtext(ev.raster_j(n_z, n_a)) for n_a in C.N_A}} for n_z in C.N_Z])
    st.markdown("**Gelernt, Median über 8 Läufe:**")
    st.table([{"Raster": f"{z['nz']} Zellen, {z['na']} Stufen", "200 000 Schritte": jtext(z[200_000]), "1 000 000 Schritte": jtext(z[1_000_000]),
               "beste gefundene Rasterregel": jtext(z["raster"])} for z in ev.lernluecke()])

st.markdown("---")

# --- Experiment 3: zwei Stellgrößen ------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Zwei Stellgrößen")
st.markdown(
    "Jetzt stehen **zwei Wagen** nebeneinander (etwa Ost-West und Nord-Süd): vier Zustandsgrößen, zwei Stellgrößen, die sich **nicht** beeinflussen. Eine **gemeinsame Tabelle** "
    "kennt nur Zellen aus allen vier Größen und Paare von Stufen. Zwei **getrennte Tabellen**, eine je Wagen, gehen nur, weil man die Unabhängigkeit vorher weiß."
)
dop = ev.doppel(zelle, int(schritte3))
m1, m2, m3 = st.columns(3)
if modus == "gemeinsam":
    m1.metric("Einträge", ganz(dop["groesse_gemeinsam"]), delta="eine Tabelle", delta_color="off")
    m2.metric("Besucht", f"{komma(100 * dop['besucht_gemeinsam'], 0)} %", delta="Mittel über 8 Läufe", delta_color="off")
else:
    m1.metric("Einträge", ganz(dop["groesse_getrennt"]), delta="zwei Tabellen zusammen", delta_color="off")
    m2.metric("Besucht", f"{komma(100 * dop['besucht_getrennt'], 0)} %", delta="Mittel über die Tabellen", delta_color="off")
werte3 = dop[modus]
m3.metric("Instabile Läufe", f"{int(np.sum(~np.isfinite(werte3)))} von {len(werte3)}", delta=f"Median J/J* {jtext(ev.v.kennzahlen(werte3)['median'])}", delta_color="off")
art, text = ev.verdict_zwei(modus, dop["gemeinsam"], dop["getrennt"], dop["ein_wagen"])
getattr(st, art)(text)
alle = [ev.doppel(z, int(schritte3)) for z in ZELLEN]
st.plotly_chart(figur_doppel([z.replace(",", " / ") for z in ZELLEN], [float(np.mean(~np.isfinite(d["gemeinsam"]))) for d in alle],
                             [float(np.mean(~np.isfinite(d["getrennt"]))) for d in alle]), width="stretch", key="bild_doppel")
st.caption(f"Anteil der {C.DOPPEL_LAEUFE} Läufe, in denen das Zwei-Wagen-System bei {ganz(schritte3)} Schritten wegläuft (Zufalls-Seed {C.SEED_MESSEN}).")

st.markdown("---")

# --- Experiment 4: Raster-Entwurf --------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Hängt es am Raster-Entwurf?")
st.caption(f"Regler links unter „Raster-Entwurf“: Stufenbereich A, Rasterbreite L, Störung. Fest: 13 Zellen je Größe, {C.ENTWURF_LAEUFE} Läufe je Punkt, vorgerechnet.")
ist_basis = (float(a_w), float(l_w), float(s_w)) == (C.A_STUFEN, C.L_RASTER, C.STOERUNG)
e50 = ev.entwurf_reihe(float(a_w), float(l_w), float(s_w), 50_000)
basis = ev.entwurf_reihe(C.A_STUFEN, C.L_RASTER, C.STOERUNG, 50_000)
art, text = ev.verdict_entwurf([z["median"] for z in e50], [z["median"] for z in basis], ist_basis)
getattr(st, art)(text)
st.plotly_chart(figur_entwurf(e50, basis, ev.entwurf_reihe(float(a_w), float(l_w), float(s_w), 20_000)), width="stretch", key="bild_entwurf")
zaehl = ev.entwurf_zaehlung(50_000)
st.markdown(
    f"**Über alle 27 Entwürfe** (A, L, Störung je drei Werte) liegt bei 50 000 Schritten **{zaehl.get(15, 0)}-mal** 15 Stufen vorn, **{zaehl.get(31, 0)}-mal** 31, "
    f"**{zaehl.get(9, 0)}-mal** 9, **{zaehl.get(5, 0)}-mal** 5, **{zaehl.get(3, 0)}-mal** 3"
    + (f" und **{zaehl[None]}-mal** ist jede Stufenzahl instabil." if zaehl.get(None) else ".")
    + " Wie gut die Tabelle am Ende ist (J/J*), hängt am Raster (A, L) und stark an der Stärke der Störung. Bei kleiner Störung sind die besten Kosten winzig; dann wird J/J* groß, auch wenn die absoluten "
    "Kosten klein sind."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Wenige Stellgrößen** | Die gemeinsame Tabelle wächst mit jeder weiteren Stellgröße. Gemessen ist nur der Schritt von einer auf zwei (oben); für mehr ist nichts gemessen. |
| **Raster von Hand** (Zellen, Breite, Stufenbereich) | Das Ergebnis hängt daran (Experiment oben). Die Tabelle startet optimistisch (Q = 0 bei Kosten). Andere Startwerte sind nur an einer Stelle probiert (Start Q = 10), ein Raster mit Zwischenwerten (Kachelung) nicht. |
| **Abzinsung 0,9 beim Lernen** | Gelernt werden abgezinste Kosten, gemessen wird der Mittelwert je Schritt. Die Abzinsung ist nur unter drei Werten (0,8, 0,9, 0,95) ausgewählt, darüber hinaus nicht untersucht. |
| **Nur gezählte Schritte** | Die Kosten **während** des Lernens sind nicht gezählt, nur die Güte der fertigen Regel. |
| **Keine Stellgrenze** | Die Beschleunigung der besten Regel darf beliebig groß sein, die Stufen enden bei ±A. |
| **Aktion nur in Stufen** | Ohne Stufen geht es auch: Die nächste Demo der Reihe, „Die Zahl direkt lernen“, ersetzt die Tabelle durch eine Regel mit zwei Gewichten. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: eine lineare Strecke mit Zustand $x$ und Stellgröße $u$, eine zufällige Störung $w$ und quadratische Kosten. Gesucht: eine Regel $u = \pi(x)$ mit kleinen mittleren Kosten je Schritt.
Q-Learning darf dabei nur $u$ aus einer Stufenmenge wählen und $x$ nur als Zellennummer sehen.

| Symbol | Bedeutung |
|---|---|
| $x = (p, v)$ | Ort und Geschwindigkeit |
| $u$ | Beschleunigung (stetig; im Verfahren eine Stufe) |
| $w$ | Störung, normalverteilt, Streuung $s = 0{,}2$ |
| $c$ | Kosten eines Schritts |
| $J(\pi)$ | mittlere Kosten je Schritt der Regel $\pi$ |
| $J^*$ | mittlere Kosten der besten Regel |
| $z(x)$ | Nummer der Rasterzelle von $x$ |
| $\mathcal{U}$ | Menge der Stufen |
| $N(z,a)$ | Besuche des Eintrags |
| $\gamma$ | Abzinsung beim Lernen |

**Strecke und Kosten.**
$$p' = p + v, \qquad v' = v + u + s\,w, \qquad c = p^2 + v^2 + u^2 .$$

**Stufen.** $\mathcal{U} = \{-A + \tfrac{2A}{n_a - 1} k : k = 0, \dots, n_a - 1\}$, $A = 2$. **Zellen:** $p$ und $v$ werden in $[-L, L]$ in $n_z$ gleiche Teile geschnitten ($L = 1{,}5$), außen an den Rand.

**Q-Learning** (nach jedem Schritt, mit $a$ = gewählte Stufe, $z' = z(x')$):
$$Q(z,a) \leftarrow Q(z,a) + \tfrac{1}{N(z,a)}\Big(c + \gamma \min_{b} Q(z', b) - Q(z,a)\Big), \qquad \gamma = 0{,}9,$$
mit Wahrscheinlichkeit $\varepsilon = 0{,}05$ eine Zufallsstufe, sonst $\arg\min_a Q(z,a)$. **Endregel:** in jeder Zelle die Stufe mit kleinstem $Q$ unter den besuchten.

**Maß.** $J/J^*$ mit $J^*$ = Kosten der Regel $u = -K^* x$ aus der Riccati-Gleichung, beide mit denselben Würfen simuliert.

**Beste gefundene Rasterregel.** Politikiteration über die Zellen auf einem feinen Zustandsgitter mit bekanntem Modell, aus drei Startregeln: die beste Regel, die diese Suche fand, kein bewiesenes Optimum.

**Literatur** (nur in Teilen gelesen). Y. Tang, S. Agrawal: *Discretizing Continuous Action Space for On-Policy Optimization*, arXiv 1901.10500 (2020): tiefe Politikgradienten mit Stufen je Stellgröße;
bester Bereich dort 7 bis 15 Stufen. Das sind andere Verfahren (PPO, TRPO, ACKTR mit Netzen), kein Q-Learning. T. P. Lillicrap u. a.: *Continuous control with deep reinforcement learning*, arXiv 1509.02971:
schon 3 Stufen für 7 Gelenke ergeben 3⁷ = 2187 gemeinsame Aktionen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
