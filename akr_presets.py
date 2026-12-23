"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import akr_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object
    hi: object
    optionen: tuple | None = None      # bei Auswahlreglern: nur diese Werte sind erlaubt


def _auswahl(url_param, caster, default, optionen):
    return SettingSpec(url_param, caster, default, optionen[0], optionen[-1], tuple(optionen))


ZELLEN = tuple(f"{nz},{na}" for nz, na in C.DOPPEL_ZELLEN)

SETTING_SPECS = {
    "nz_wahl": _auswahl("nz", int, C.DEFAULT_N_Z, C.N_Z),
    "na_wahl": _auswahl("na", int, C.DEFAULT_N_A, C.N_A),
    "schritte_wahl": _auswahl("t", int, C.DEFAULT_SCHRITTE, C.SCHRITTE_LIVE),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "nz2_wahl": _auswahl("nz2", int, C.DEFAULT_N_Z, C.N_Z),
    "schritte2_wahl": _auswahl("t2", int, 20_000, C.MARKEN),
    "zelle_wahl": _auswahl("zelle", str, "7,5", ZELLEN),
    "schritte3_wahl": _auswahl("t3", int, C.DOPPEL_MARKEN[0], C.DOPPEL_MARKEN),
    "modus_wahl": _auswahl("modus", str, C.DOPPEL_MODI[0], C.DOPPEL_MODI),
    "a_wahl": _auswahl("a", float, C.A_STUFEN, C.ENTWURF_A),
    "l_wahl": _auswahl("l", float, C.L_RASTER, C.ENTWURF_L),
    "s_wahl": _auswahl("s", float, C.STOERUNG, C.ENTWURF_S),
}
PRESET_KEYS = {"nz": "nz_wahl", "na": "na_wahl", "schritte": "schritte_wahl", "seed": "seed_input", "nz2": "nz2_wahl", "schritte2": "schritte2_wahl",
               "zelle": "zelle_wahl", "schritte3": "schritte3_wahl", "modus": "modus_wahl", "a": "a_wahl", "l": "l_wahl", "s": "s_wahl"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def begrenze(spec: SettingSpec, roh):
    """Wert aus der Adresszeile: in den Typ wandeln, Zahlen auf die nächste erlaubte Stufe bzw. die Grenzen setzen; None, wenn unbrauchbar."""
    try:
        wert = spec.caster(roh)
    except (ValueError, TypeError):
        return None
    if spec.caster is float and wert != wert:
        return None
    if spec.optionen is not None:
        if spec.caster is str:
            return wert if wert in spec.optionen else None
        return min(spec.optionen, key=lambda o: abs(o - wert))
    return min(spec.hi, max(spec.lo, wert))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglerstufen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = begrenze(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
