# Stufen statt Zahl – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-aktionsraster-demo.streamlit.app/)**

Erste Demo der Reihe „Stetige Aktionen“ in den Konzepte-Demos für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Reihe fragt, wie man lernt, wenn die Aktion eine Zahl ist: eine Beschleunigung, eine
Menge, ein Preis. Diese Demo nimmt den naheliegenden Ausweg, den **Tabellen**: Man erlaubt nur wenige **Stufen** und lernt mit Q-Learning. Die nächste Demo der Reihe, „Die Zahl direkt lernen“, ersetzt die Tabelle.

Vehikel ist ein Wagen mit Ort und Geschwindigkeit: die Beschleunigung ist die Aktion, eine kleine Störung wirkt mit, jeder Schritt kostet Ort² + Geschwindigkeit² + Beschleunigung². Weil die Strecke bekannt ist, lässt sich die beste Regel
ausrechnen. Damit hat jede gelernte Regel ein Maß: **J/J\*** (mittlere Kosten je Schritt durch die der besten Regel; 1 ist perfekt).

## Kernfrage

Wie viele Stufen braucht eine Tabelle, wenn die Daten knapp sind? Und was passiert mit zwei Stellgrößen? Mehr Stufen regeln feiner, machen die Tabelle aber größer: Zahl der Einträge = n_z² · n_a.

## Modell

- **Strecke:** Ort p, Geschwindigkeit v; p' = p + v, v' = v + u + 0,2 · w (w normalverteilt), Kosten p² + v² + u² je Schritt. Ohne Stellgrenze. Die beste Regel ist u = −K·(p, v) aus der Riccati-Gleichung.
- **Raster:** n_z Zellen je Zustandsgröße in [−1,5; 1,5] (außerhalb zählt die Randzelle), n_a Stufen in [−2; 2].
- **Q-Learning:** Kosten minimieren, Abzinsung 0,9, mit 5 % Zufallsstufe, Lernrate 1/N(Zelle, Stufe), Episoden zu 50 Schritten mit zufälligem Start (Standardnormalverteilung je Größe). Die Tabelle startet mit Q = 0. Endregel: je Zelle die besuchte Stufe mit dem kleinsten Q,
  in nie besuchten Zellen die Beschleunigung 0. Epsilon, Exponent der Lernrate und Abzinsung sind auf Zufalls-Seed 500 aus 27 Kombinationen abgestimmt (drei Raster, 50 000 und 200 000 Schritte, 8 Läufe); der gewählte Exponent 1 liegt am Rand des Gitters.
- **Maß:** J/J* aus der Simulation (200 Läufe zu 500 Schritten, die ersten 100 nicht gezählt, gleiche Würfe für gelernte und beste Regel). **instabil:** mehr als 1 % der Läufe mit |x| > 10 in den letzten 100 Schritten.
- Formeln im Expander „📐 Mathematische Formulierung“ der App.

## Methodik

- **Gelernte Tabelle:** ein Lauf live in der App (höchstens 50 000 Schritte); die Reihen über 32 Läufe (Zufalls-Seed 1000) liegen vorgerechnet in `akr_daten.json` (`python tools/akr_erzeugen.py`, Prüfen mit `--check`).
- **Beste gefundene Rasterregel** (ohne Lernen): Politikiteration über die Rasterzellen auf einem feinen Zustandsgitter mit bekanntem Modell, aus drei Startregeln; das beste Ergebnis. Das ist die beste Regel, die die Suche fand, kein bewiesenes Optimum (bei manchen Rastern lassen sich einzelne Zellen noch um rund 1 % verbessern).
- **Vergleich:** dieselbe Strecke, eine Regel mit zwei Gewichten, mit REINFORCE oder einem Kritiker aus 16 000 Schritten gelernt (Kosten aus der Formel).
- **Zum Namen:** „REINFORCE“ steht hier für ein Verfahren in Anlehnung an Williams (1992, Machine Learning 8, 229–256, Abschnitte 4 bis 6), nicht für dessen Verfahren unverändert: Die Demo verrechnet je Schritt die Restkosten der Episode (in der Arbeit: eine Bewertung am Episodenende, den Fall je Schritt deutet sie nur an) und schätzt die Basislinie aus demselben Stapel (dort darf die Basislinie nicht von den Ausgaben der Politik abhängen). Auch der natürliche, gekappte Schritt geht über ihre Form hinaus (dort hängt die Schrittweite höchstens von den Gewichten und der Zeit ab). Die Sätze der Arbeit nimmt die Demo deshalb nicht in Anspruch.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: J/J* im Median, Wagen wie oben, A = 2 und Raster [−1,5; 1,5], wenn nichts anderes steht. Gemessen sind nur 3, 5, 9, 15 und 31 Stufen.

### Die Stufenzahl (32 Läufe, Zufalls-Seed 1000)

13 Zellen je Zustandsgröße:

| Schritte | 3 Stufen | 5 Stufen | 9 Stufen | 15 Stufen | 31 Stufen |
|---|---|---|---|---|---|
| 10 000 | instabil | 7,92 | 17,89 | instabil | instabil |
| 20 000 | instabil | 4,69 | **2,28** | 4,83 | 20,66 |
| 50 000 | instabil | 4,51 | 2,01 | **1,59** | 1,78 |
| 200 000 | instabil | 4,39 | 1,97 | 1,50 | **1,39** |

- Über alle 20 Kombinationen aus 5 Rastern (5, 7, 9, 13, 21 Zellen) und 4 Budgets (10 000, 20 000, 50 000, 200 000 Schritte) liegt die beste Stufenzahl 9-mal mitten im Bereich, 10-mal bei 31 und 1-mal (21 Zellen, 10 000 Schritte) ist jede instabil. Bei 10 000 Schritten hängt die beste Zahl am Zufalls-Seed (Gegenprobe mit Seed 2000, Messung dieser README, nicht im Test).
- Bei 200 000 Schritten liegen in allen 5 Rastern 31 Stufen vorn, bei 7 und 21 Zellen aber höchstens 5 % vor 15 Stufen.
- Bei 20 000 Schritten liegt die beste Zahl bei 31 (5 und 7 Zellen), 15 (9 Zellen), 9 (13 Zellen) und 5 (21 Zellen).
- Mit 3 Stufen (−2, 0, 2) ist der Median in allen 20 Kombinationen dieser Reihe instabil.
- **Deutung, nicht einzeln gemessen:** Bei 13 Zellen und 15 Stufen sind nach 20 000 Schritten 98 % der Einträge besucht, der Median ist trotzdem 4,83 gegen 2,28 mit 9 Stufen. Die Schritte verteilen sich dann auf 2 535 statt 1 521 Einträge, im Mittel
  etwa 8 statt 13 Besuche je Eintrag; vermutlich wird jeder zu selten besucht. Ob der Start mit Q = 0, der jede Stufe erst ausprobieren lässt, dabei mitwirkt, ist offen:
  Eine Probe mit Start Q = 10 fällt je nach Zufalls-Seed besser oder schlechter aus (Messung dieser README, nicht im Test).

### Was das Raster (Zellen und Stufen) ohne Lernen kostet (beste gefundene Rasterregel)

| Zellen je Größe | 3 | 5 | 9 | 15 | 31 Stufen |
|---|---|---|---|---|---|
| 5 | 16,03 | 5,05 | 3,11 | 2,37 | 2,20 |
| 9 | 14,64 | 4,18 | 2,12 | 1,66 | 1,44 |
| 13 | 13,91 | 3,88 | 1,85 | 1,42 | 1,25 |
| 21 | 13,56 | 3,79 | 1,72 | 1,28 | 1,13 |

### Das Lernen holt die Rasterregel nicht ein (8 Läufe)

| Raster (Zellen, Stufen) | beste gefundene Rasterregel | gelernt, 200 000 Schritte | gelernt, 1 000 000 Schritte |
|---|---|---|---|
| 5, 5 | 5,05 | 7,06 | 6,54 (1 von 8 instabil) |
| 7, 9 | 2,23 | 3,14 | 2,78 |
| 9, 15 | 1,66 | 1,94 | 1,81 |

Bei 5 Zellen und 5 Stufen täuschen 8 Läufe: Mit 32 Läufen derselben Reihe (Zufalls-Seed 1000) laufen bei 200 000 Schritten 12 weg (Median 8,82), obwohl von den ersten 8 keiner wegläuft.

### Zum Vergleich: die Aktion direkt als Zahl

Eine Regel mit zwei Gewichten, gelernt aus 16 000 Schritten (32 Läufe, Zufalls-Seed 1000, J/J* aus der Formel): REINFORCE im Median 1,003, mit einem Kritiker 1,000. Das Vorwissen ist nicht gleich: Die Form der Regel ist
vorgegeben und passt bei dieser Strecke genau, und gestartet wird beim 0,6-Fachen der besten Regel (J/J* 1,44). Die Tabelle startet ohne dieses Wissen.

### Zwei Stellgrößen (zwei Wagen, 8 Läufe, Zufalls-Seed 1000)

Zwei Wagen, die sich nicht beeinflussen: vier Zustandsgrößen, zwei Stellgrößen. Instabile Läufe von 8 bei 200 000 / 1 000 000 Schritten:

| Raster (Zellen, Stufen) | Einträge: gemeinsam / zwei Tabellen | eine gemeinsame Tabelle | zwei getrennte Tabellen |
|---|---|---|---|
| 3, 3 | 729 / 54 | 8 / 8 | 8 / 8 |
| 3, 5 | 2 025 / 90 | 8 / 8 | 8 / 7 |
| 5, 3 | 5 625 / 150 | 8 / 8 | 7 / 7 |
| 5, 5 | 15 625 / 250 | 8 / 8 | 5 / 5 |
| 7, 5 | 60 025 / 490 | 8 / 8 | 0 / 0 |
| 7, 7 | 117 649 / 686 | 8 / 8 | 0 / 0 |

- Die gemeinsame Tabelle läuft in allen 6 Rastern in allen 8 Läufen weg, auch nach 1 000 000 Schritten.
- Zwei getrennte Tabellen mit 7 Zellen und 5 bzw. 7 Stufen sind nach 1 000 000 Schritten stabil (J/J* im Median 5,04 bzw. 3,50), etwa so gut wie ein einzelner Wagen (5,05 bzw. 3,50). Das geht nur, weil man die Unabhängigkeit der Wagen schon weiß.
- Die aus den zwei Einzelregeln zusammengesetzte Regel ist eine Regel der gemeinsamen Tabelle mit demselben Raster. Die gemeinsame Tabelle kann also eine stabile Regel darstellen; in diesen Läufen wird sie nur nicht gelernt.
- Das heißt nicht, dass Tabellen an zwei Stellgrößen grundsätzlich scheitern: gemessen ist dieses Verfahren mit diesen Rastern und Budgets.

### Raster-Entwurf (13 Zellen, 16 Läufe je Punkt, Zufalls-Seed 1000)

Stufenbereich A ∈ {1, 2, 4}, Rasterbreite L ∈ {1; 1,5; 3}, Störung s ∈ {0,05; 0,2; 0,5}: 27 Entwürfe.

| Schritte | 3 Stufen | 5 Stufen | 9 Stufen | 15 Stufen | 31 Stufen | alle instabil |
|---|---|---|---|---|---|---|
| beste Zahl bei 20 000 | 0 | 1 | 15 | 2 | 1 | 8 |
| beste Zahl bei 50 000 | 0 | 0 | 1 | 15 | 7 | 4 |

- Ändert man nur **eine** Größe gegenüber A = 2, L = 1,5, s = 0,2 (sechs Varianten), bleibt bei 20 000 Schritten in allen 7 Fällen 9 vorn; bei 50 000 Schritten meist 15 (bei A = 1 und s = 0,5 gleichauf mit 9, höchstens 5 % Abstand), bei s = 0,05 dagegen 31.
- J/J* hängt am Raster (A, L) und stark an der Stärke der Störung: bei 50 000 Schritten erreichen 16 der 27 Entwürfe im Median nicht einmal J/J* 3 (alle 9 mit s = 0,05, 6 mit s = 0,5, nur 1 mit s = 0,2).
  Bei s = 0,05 sinken die besten Kosten viel stärker als die der Tabelle, J/J* wird deshalb groß.
- A = 2 ist nicht in jedem Fall der beste Bereich: Bei Störung 0,2 ist A = 1 besser (L = 1,5, 50 000 Schritte, 15 Stufen: 1,45 statt 1,60), bei Störung 0,5 ist A = 1 mit allen gemessenen Rasterbreiten und Stufenzahlen instabil.

## Ehrliche Grenzen

- **Eine Strecke:** der Wagen (und zwei davon nebeneinander). Er ist linear mit quadratischen Kosten, die beste lineare Regel ist hier die beste überhaupt. Für andere Strecken ist nichts gemessen.
- **Die „beste gefundene Rasterregel“ ist nur die beste, die die Suche fand,** kein bewiesenes Optimum. Liegt eine gelernte Regel darunter, ist das kein Widerspruch.
- **Raster von Hand:** Zellenzahl, Rasterbreite L und Stufenbereich A sind gesetzt. A = 2 ist nicht in jedem Fall der beste Bereich (siehe Raster-Entwurf).
- **Gemessen sind nur 3, 5, 9, 15 und 31 Stufen.** „Die beste Zahl“ heißt: die beste unter diesen.
- **Die Verdikt-Schwellen sind gesetzt, nicht hergeleitet:** „Raster zu grob“ ab J/J* 1,5 der Rasterregel, „Noch weit von der Rasterregel“ ab mehr als 25 % Abstand zu ihr, „Nachbarn gleich“ bis 5 %, „Entwurf unbrauchbar“ ab Median 3.
- **Abgestimmt wird auf drei Rastern**, der Exponent 1 der Lernrate liegt am Rand des Gitters. Gelernt werden abgezinste Kosten (0,9), gemessen wird der Mittelwert je Schritt.
- **Der eine Live-Lauf kann Glück oder Pech haben;** die Reihen nehmen 32 Läufe (8 bzw. 16 bei den längsten und bei den Nebenmessungen).

## Befunde und Korrekturen gegenüber dem Plan

- **Leere Einträge erklären nicht allein,** warum viele Stufen schaden: Bei 13 Zellen und 15 Stufen sind nach 20 000 Schritten 98 % besucht, und der Median ist trotzdem rund doppelt so hoch wie mit 9 Stufen. Bei großen Tabellen (21 Zellen, 31 Stufen: 45 % besucht) bleibt außerdem viel leer. „Jeder Eintrag wird selten besucht“ ist eine Deutung.
- **Raster ohne Lernen:** Der Wert 3,11 gehört zu 5 Zellen und **9** Stufen, nicht zu 5 Stufen (dort 5,05).
- **„Bei grobem Raster gewinnt die feinste Stufenzahl“** gilt bei 10 000 Schritten nicht durchweg: mit 7 Zellen (und in dieser Reihe auch mit 5) liegen dort 15 Stufen vorn.
- **Raster-Entwurf:** Der Befund „9 Stufen bei 20 000, 15 bei 50 000 Schritten (bei s = 0,05 dann 31)“ gilt ungefähr, wenn man eine Größe ändert (Raster-Entwurf oben). Über alle 27 Kombinationen ist er weniger einheitlich (Tabelle oben), und 16 davon kommen bei 50 000 Schritten im Median nicht unter J/J* 3.
- **Live nur bis 50 000 Schritte** (statt 200 000), damit ein Klick schnell bleibt; die 200 000er Werte sind vorgerechnet.
- **Die Grenze „Entwurf unbrauchbar“ (Median über 3)** ist neu gesetzt.

## Tests

190 Tests (`pytest tests/`):

- **Handwerte und Grundbausteine** (`test_algorithm.py`): Zufall gegen reine Ganzzahlrechnung, Riccati, die linearen Lernverfahren und die Rechnungen „von Hand“ der App.
- **Gegenproben mit anderem Rechenweg** (`test_oracle_aktionsraster.py`): die Vektorschleife gegen eine reine Schleife je Lauf über `w.schritt`, der Live-Lauf bitgleich mit der Vektorschleife, die Suche nach der Rasterregel gegen alle 27 Regeln am Skalar,
  die Bewertung gegen eine reine Schleife, die zusammengesetzte Regel gegen die zwei Einzelregeln.
- **Aussagen dieser README** (`test_claims.py`, `test_claims_rest.py`): jede Zahl der Befunde außer den zwei als „nicht im Test“ markierten Gegenproben aus `akr_daten.json`; je ein Ausschnitt der Hauptreihe, der Rasterregel, der linearen Regeln, der
  Einzelwagen hinter den zwei Tabellen und des Raster-Entwurfs wird mit dem Code neu gerechnet. Die Reihen der gemeinsamen Tabelle und mit 1 000 000 Schritten werden nicht neu gerechnet (dafür `python tools/akr_erzeugen.py --check`).
- **Verdikte, Presets, Randfälle, Oberfläche:** jeder Zweig der Verdikte, je Preset die erwarteten Verdikt-Zeilen, Grenzen der Regler, Adresszeile, AppTest, Layout.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `akr_welt.py`, `akr_rng.py`, `akr_verfahren.py` | Strecke, eigener Zufall (SplitMix64) und lineare Lernverfahren (Kopien, nur die Importzeilen geändert) |
| `akr_q.py` | Q-Learning auf dem Raster, viele Läufe gleichzeitig; Bewertung |
| `akr_live.py` | Ein Lauf in reiner Python-Schleife (für die App) |
| `akr_bestgitter.py` | Beste gefundene Rasterregel ohne Lernen |
| `akr_evaluation.py` | Kennzahlen, Verdikte, Live-Lauf, Zugriff auf `akr_daten.json` |
| `akr_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `akr_presets.py`, `akr_constants.py` | Permalink, Presets, Regler und feste Werte |
| `akr_layout.py`, `modul_frisch.py` | Fester Kopf; Neuladen der Module nach einem Update |
| `akr_pdf_export.py` | PDF-Bericht (nur auf Klick) |
| `akr_daten.json`, `tools/akr_erzeugen.py` | Vorgerechnete Reihen und ihr Erzeuger |
| `tests/` | Handwerte, Gegenproben, Verdikte, Presets, Layout, App, Aussagen der README |

## Bewusst nicht enthalten

- **Andere Startwerte, Kachelung und andere Näherungen zwischen den Zellen:** Andere Startwerte sind nur an einer Stelle probiert (Start Q = 10, siehe die Befunde), Kachelung und andere Näherungen nicht; sie können die Zahlen verschieben. Die Tabelle startet mit Q = 0; bei Kosten ist das ein optimistischer Start (unversuchte Stufen gelten als die billigsten).
- **Stetige Aktion als Zahl lernen:** das ist die nächste Demo der Reihe. `dp-grenze-demo` wählt Bestellmengen als Stufen mit einem Netz, `policy-gradient-demo` lernt mit Softmax über endliche Aktionen; beide sind andere Fragen.
- **Tiefe Verfahren mit Stufen je Stellgröße** (Netze, die für jede Stellgröße getrennt eine Stufe wählen): nicht gebaut; die Literatur dazu nennt die App.
- **Kosten während des Lernens:** gezählt ist nur die Güte der fertigen Regel.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 12800
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -q
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
