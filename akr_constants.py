"""Konstanten: Reglerstufen, feste Annahmen, Farben und Presets."""

# Raster: n_z Zellen je Zustandsgröße in [-L, L], n_a Stufen der Beschleunigung in [-A, A]
N_Z = (5, 7, 9, 13, 21)
N_A = (3, 5, 9, 15, 31)
DEFAULT_N_Z, DEFAULT_N_A = 13, 9
L_RASTER, A_STUFEN = 1.5, 2.0

# Q-Learning (Einstellung auf Zufalls-Seed 500 gewählt, siehe tools/akr_erzeugen.py)
EPS, OMEGA, GAMMA, T_EPISODE = 0.05, 1.0, 0.9, 50
STOERUNG = 0.2          # Streuung der Störung am Wagen

# Live: ein Lauf, Schritte höchstens so viele, dass ein Klick schnell bleibt
SCHRITTE_LIVE = (1_000, 5_000, 10_000, 20_000, 50_000)
DEFAULT_SCHRITTE = 20_000
ZWISCHENSTAENDE = (200, 1_000, 5_000, 10_000, 20_000, 50_000)     # Schrittzahlen, an denen die Tabelle gezeigt wird
SEED_MAX, DEFAULT_SEED = 999999, 1

# Vorgerechnete Reihen
MARKEN = (10_000, 20_000, 50_000, 200_000)
LAEUFE = 32
SEED_MESSEN, SEED_ABSTIMMEN = 1000, 500
ABSTIMM_GITTER = {"eps": (0.02, 0.05, 0.1), "omega": (0.6, 0.8, 1.0), "gamma": (0.8, 0.9, 0.95)}
ABSTIMM_ZELLEN = ((7, 7), (9, 15), (13, 9))
ABSTIMM_MARKEN = (50_000, 200_000)
ABSTIMM_LAEUFE = 8

LANG_ZELLEN = ((5, 5), (7, 9), (9, 15))
LANG_MARKEN = (200_000, 1_000_000)
LANG_LAEUFE = 8

# Gegenprobe zum Raster-Entwurf (bei n_z = 13)
ENTWURF_N_Z = 13
ENTWURF_A = (1.0, 2.0, 4.0)
ENTWURF_L = (1.0, 1.5, 3.0)
ENTWURF_S = (0.05, 0.2, 0.5)
ENTWURF_MARKEN = (20_000, 50_000)
ENTWURF_LAEUFE = 16

# Zwei Stellgrößen
DOPPEL_ZELLEN = ((3, 3), (3, 5), (5, 3), (5, 5), (7, 5), (7, 7))
DOPPEL_MARKEN = (200_000, 1_000_000)
DOPPEL_LAEUFE = 8
DOPPEL_MODI = ("gemeinsam", "getrennt")

# Vergleich: lineare Regel mit zwei Gewichten, aus denselben Schritten gelernt (Einstellungen der Reihe, Wagen)
LINEAR = {
    "reinforce": {16_000: dict(sigma=0.3, alpha=0.03, schritt="natur", dmax=0.1, T=20, E=4)},
    "kritiker": {16_000: dict(sigma_e=1.0, jede=50)},
}
LINEAR_START = 0.6          # Startregel: 0,6 mal die beste Regel

# Verdikt-Schwellen (gesetzt, nicht hergeleitet)
RASTER_ZU_GROB = 1.5            # beste gefundene Rasterregel schlechter als das: Raster zu grob
DATEN_REICHEN_NICHT = 1.25      # gelernt schlechter als Rasterregel mal diesem Faktor: noch weit von der Rasterregel
NAH = 1.05                      # Mediane, die sich um höchstens 5 % unterscheiden, gelten als gleich
ENTWURF_UNBRAUCHBAR = 3.0       # beste Stufenzahl im Median schlechter als das: Entwurf unbrauchbar

FARBE_GELERNT = "#2F6B65"
FARBE_REF = "#c0392b"
FARBE_ALT = "#4c78a8"
FARBE_GRAU = "rgba(150,150,150,0.55)"

PRESETS = {
    "Wenig Daten: 9 Stufen": {"nz": 13, "na": 9, "schritte": 20_000, "nz2": 13, "schritte2": 20_000},
    "Zu viele Stufen für die Daten": {"nz": 13, "na": 31, "schritte": 20_000, "nz2": 13, "schritte2": 20_000},
    "Grobes Raster": {"nz": 5, "na": 15, "schritte": 50_000, "nz2": 5, "schritte2": 50_000},
    "Viel Daten: feine Stufen": {"nz": 13, "na": 15, "schritte": 50_000, "nz2": 13, "schritte2": 200_000},
    "Zwei Stellgrößen": {"zelle": "7,5", "schritte3": 1_000_000, "modus": "gemeinsam"},
}
PRESET_HELP = {
    "Wenig Daten: 9 Stufen": "13 Zellen je Größe, 9 Stufen, 20 000 Schritte.",
    "Zu viele Stufen für die Daten": "13 Zellen je Größe, 31 Stufen, 20 000 Schritte: im Mittel nicht einmal 4 Besuche je Eintrag.",
    "Grobes Raster": "Nur 5 Zellen je Größe: schon die beste Regel auf diesem Raster ist weit vom Optimum entfernt.",
    "Viel Daten: feine Stufen": "13 Zellen, 15 Stufen, 50 000 Schritte; das Experiment zur Stufenzahl zeigt 200 000.",
    "Zwei Stellgrößen": "Zwei Wagen, eine gemeinsame Tabelle mit 60 025 Einträgen, 1 000 000 Schritte.",
}
