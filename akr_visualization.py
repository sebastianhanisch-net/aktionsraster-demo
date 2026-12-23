"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import akr_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def zellenmitten(nz: int, L: float = C.L_RASTER) -> list:
    return [round(float((i + 0.5) / nz * 2 * L - L), 3) for i in range(nz)]


def figur_regel(feld, hinweis_unbesucht: bool = True):
    """Wärmekarte: Beschleunigung je Zelle (x = Ort, y = Geschwindigkeit); graue Zellen wurden nie besucht."""
    nz = feld.shape[0]
    m = zellenmitten(nz)
    fig = go.Figure()
    grau = np.where(np.isnan(feld), 1.0, np.nan)
    if hinweis_unbesucht and np.isnan(feld).any():
        fig.add_trace(go.Heatmap(x=m, y=m, z=grau, colorscale=[[0, "#9a9a9a"], [1, "#9a9a9a"]], showscale=False, hovertemplate="nie besucht<extra></extra>"))
    fig.add_trace(go.Heatmap(x=m, y=m, z=np.round(feld, 3), zmin=-C.A_STUFEN, zmax=C.A_STUFEN, colorscale="RdBu_r",
                             colorbar=dict(title=dict(text="u", side="top"), tickvals=[-2, 0, 2]),
                             hovertemplate="Ort %{x:.2f}, Geschwindigkeit %{y:.2f}: Beschleunigung %{z:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="Ort")
    fig.update_yaxes(title_text="Geschwindigkeit")
    return _base(fig, height=330)


def _mit_instabil(werte, deckel):
    """Instabile Werte (unendlich) auf den Deckel setzen; die Marke zeigt sie dort als Kreuz."""
    return [deckel if not np.isfinite(w) else float(w) for w in werte]


def figur_verlauf(marken, werte, raster):
    """J/J* der gelernten Tabelle über die Schritte, dazu die beste gefundene Rasterregel als Linie."""
    endlich = [w for w in list(werte) + [raster] if np.isfinite(w)]
    deckel = max(endlich + [5.0]) * 1.6
    x = [f"{m:,}".replace(",", " ") for m in marken]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=_mit_instabil(werte, deckel), mode="lines+markers", line=dict(color=C.FARBE_GELERNT, width=3), name="gelernte Tabelle",
                             marker=dict(size=10, symbol=["x" if not np.isfinite(w) else "circle" for w in werte]),
                             text=["instabil" if not np.isfinite(w) else f"{w:.2f}" for w in werte], hovertemplate="%{x} Schritte: %{text}<extra></extra>"))
    if np.isfinite(raster):
        fig.add_hline(y=raster, line=dict(color=C.FARBE_REF, dash="dash"), annotation_text="beste gefundene Rasterregel", annotation_position="top left")
    fig.add_hline(y=1.0, line=dict(color="rgba(128,128,128,0.6)", dash="dot"), annotation_text="beste Regel ohne Stufen", annotation_position="bottom left")
    fig.update_yaxes(title_text="J/J* (kleiner ist besser)", type="log")
    fig.update_xaxes(title_text="Schritte in der Umgebung", type="category")
    return _base(fig)


def figur_stufen(reihe):
    """Median und 90-%-Wert von J/J* über die Stufenzahl; instabil als Kreuz am oberen Rand."""
    x = [str(z["na"]) for z in reihe]
    alle = [z[k] for z in reihe for k in ("median", "q90") if np.isfinite(z[k])]
    deckel = max(alle + [3.0]) * 1.8
    fig = go.Figure()
    for schluessel, name, farbe, strich in (("median", "Median", C.FARBE_GELERNT, "solid"), ("q90", "90 % der Läufe höchstens", C.FARBE_ALT, "dash")):
        werte = [z[schluessel] for z in reihe]
        fig.add_trace(go.Scatter(x=x, y=_mit_instabil(werte, deckel), mode="lines+markers", name=name, line=dict(color=farbe, width=2, dash=strich),
                                 marker=dict(size=10, symbol=["x" if not np.isfinite(w) else "circle" for w in werte]),
                                 text=["instabil" if not np.isfinite(w) else f"{w:.2f}" for w in werte], hovertemplate="%{x} Stufen: %{text}<extra></extra>"))
    fig.update_xaxes(title_text="Stufen der Beschleunigung", type="category")
    fig.update_yaxes(title_text="J/J* (Kreuz: instabil)", type="log")
    return _base(fig)


def figur_doppel(zellen, gemeinsam, getrennt):
    """Anteil instabiler Läufe je Zelle: gemeinsame Tabelle gegen zwei getrennte."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=zellen, y=gemeinsam, name="eine gemeinsame Tabelle", marker_color=C.FARBE_REF, hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    fig.add_trace(go.Bar(x=zellen, y=getrennt, name="zwei getrennte Tabellen", marker_color=C.FARBE_GELERNT, hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    fig.update_yaxes(title_text="Anteil instabiler Läufe", tickformat=".0%", range=[0, 1.05])
    fig.update_xaxes(title_text="Raster (Zellen je Größe, Stufen)", type="category")
    fig.update_layout(barmode="group")
    return _base(fig)


def figur_entwurf(reihe, basis, reihe_kurz):
    """Median über die Stufenzahl: gewählter Entwurf (50 000 und 20 000 Schritte) und Grundfall."""
    x = [str(z["na"]) for z in reihe]
    alle = [z["median"] for r in (reihe, basis, reihe_kurz) for z in r if np.isfinite(z["median"])]
    deckel = max(alle + [3.0]) * 1.8
    fig = go.Figure()
    for r, name, farbe, strich in ((reihe, "dieser Entwurf, 50 000 Schritte", C.FARBE_GELERNT, "solid"),
                                   (reihe_kurz, "dieser Entwurf, 20 000 Schritte", C.FARBE_ALT, "dash"),
                                   (basis, "Grundfall, 50 000 Schritte", "rgba(128,128,128,0.8)", "dot")):
        werte = [z["median"] for z in r]
        fig.add_trace(go.Scatter(x=x, y=_mit_instabil(werte, deckel), mode="lines+markers", name=name, line=dict(color=farbe, width=2, dash=strich),
                                 marker=dict(size=9, symbol=["x" if not np.isfinite(w) else "circle" for w in werte]),
                                 text=["instabil" if not np.isfinite(w) else f"{w:.2f}" for w in werte], hovertemplate="%{x} Stufen: %{text}<extra></extra>"))
    fig.update_xaxes(title_text="Stufen der Beschleunigung", type="category")
    fig.update_yaxes(title_text="Median J/J* (Kreuz: instabil)", type="log")
    return _base(fig)
