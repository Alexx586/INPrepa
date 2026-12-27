from __future__ import annotations

from pathlib import Path
from typing import Any
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -----------------------------------------------------------------------------
# Configuration générale
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent if APP_DIR.name == "app" else APP_DIR
MODELS_DIR = ROOT_DIR / "models"
MODEL_DEBUT_PATH = MODELS_DIR / "modele_debut.joblib"
MODEL_S1_PATH = MODELS_DIR / "modele_apres_s1.joblib"

TARGET_LABELS = {
    0: "Passage / admission",
    1: "Rattrapage / redoublement",
    2: "Abandon / renvoi",
}
TARGET_ORDER = [TARGET_LABELS[0], TARGET_LABELS[1], TARGET_LABELS[2]]
TARGET_COLORS = {
    TARGET_LABELS[0]: "#2D7A68",
    TARGET_LABELS[1]: "#C18B36",
    TARGET_LABELS[2]: "#B6535A",
}

FEATURES_DEBUT = [
    "Filiere_Prepa",
    "Annee_Cycle",
    "Serie_Bac",
    "Note_Bac_Maths",
    "Note_Bac_Physique",
    "Age_Entree",
]
FEATURES_APRES_S1 = FEATURES_DEBUT + [
    "Moyenne_Colles_S1",
    "Tendance_Colles",
    "Heures_Absences_S1",
    "Moyenne_Gen_S1",
]

CATEGORICAL_FEATURES = ["Filiere_Prepa", "Annee_Cycle", "Serie_Bac"]
NUMERIC_FEATURES = [
    "Note_Bac_Maths",
    "Note_Bac_Physique",
    "Age_Entree",
    "Moyenne_Colles_S1",
    "Tendance_Colles",
    "Heures_Absences_S1",
    "Moyenne_Gen_S1",
]

FILIERE_OPTIONS = ["MPSI", "PCSI", "BCPST", "ECS"]
SERIE_OPTIONS_BY_FILIERE = {
    "ECS": ["B", "C", "D"],
    "MPSI": ["C", "D", "E"],
    "PCSI": ["C", "D", "E"],
    "BCPST": ["C", "D", "E"],
}

st.set_page_config(
    page_title="INP-HB | Suivi académique",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Charte graphique : thème clair et contraste renforcé
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --navy: #17324D;
        --navy-deep: #10263A;
        --blue: #245B7A;
        --teal: #24745F;
        --ink: #1B2B38;
        --muted: #536779;
        --line: #D8E1E8;
        --surface: #FFFFFF;
        --canvas: #F2F5F8;
        --soft-blue: #EAF1F6;
    }

    /* Base générale : ne jamais laisser le thème du navigateur décider du contraste. */
    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] .main {
        background: var(--canvas) !important;
        color: var(--ink) !important;
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif !important;
    }
    .stApp * {
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    }

    /* Préserver la police Material Symbols utilisée par les icônes Streamlit.
       Sans cette exception, l'icône "upload" du file_uploader apparaît comme du texte. */
    .stApp [data-testid="stIconMaterial"],
    .stApp .material-symbols-rounded,
    .stApp .material-symbols-outlined,
    .stApp .material-symbols-sharp {
        font-family: "Material Symbols Rounded" !important;
        font-weight: normal !important;
        font-style: normal !important;
        font-size: 24px !important;
        line-height: 1 !important;
        letter-spacing: normal !important;
        text-transform: none !important;
        white-space: nowrap !important;
        word-wrap: normal !important;
        direction: ltr !important;
        font-feature-settings: "liga";
        -webkit-font-feature-settings: "liga";
        -webkit-font-smoothing: antialiased;
    }
    .block-container {
        max-width: 1500px;
        padding-top: 1.45rem;
        padding-bottom: 3rem;
    }
    [data-testid="stAppViewContainer"] .main .block-container {
        color: var(--ink) !important;
    }

    /* Texte courant et titres : couleurs foncées explicites sur fond clair. */
    [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"],
    [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] p,
    [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] li,
    [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] span,
    [data-testid="stAppViewContainer"] .main .stCaption,
    [data-testid="stAppViewContainer"] .main p,
    [data-testid="stAppViewContainer"] .main li {
        color: #263B4B !important;
    }
    h1, h2, h3, h4,
    [data-testid="stAppViewContainer"] .main h1,
    [data-testid="stAppViewContainer"] .main h2,
    [data-testid="stAppViewContainer"] .main h3,
    [data-testid="stAppViewContainer"] .main h4 {
        color: var(--navy) !important;
        letter-spacing: -0.025em;
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif !important;
    }
    h1 { font-size: 1.95rem !important; font-weight: 760 !important; }
    h2 { font-size: 1.42rem !important; font-weight: 730 !important; }
    h3 { font-size: 1.12rem !important; font-weight: 700 !important; }

    /* Barre latérale : fond sombre, textes clairs uniquement dans cette zone. */
    [data-testid="stSidebar"] {
        background: var(--navy-deep) !important;
        border-right: 1px solid rgba(255,255,255,.10);
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #E8EFF4 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: .68rem .72rem;
        border-radius: 8px;
        font-weight: 550;
        font-size: .92rem;
        line-height: 1.35;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,.09);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #E8EFF4 !important; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18) !important; }
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #C5D2DC !important; }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #DCE6ED !important; }

    .brand-block { padding: .42rem 0 1rem 0; }
    .brand-name {
        color: #FFFFFF !important;
        font-size: 1.26rem;
        line-height: 1.3;
        font-weight: 780;
        letter-spacing: .02em;
    }
    .brand-subtitle {
        color: #C5D2DC !important;
        font-size: .79rem;
        line-height: 1.55;
        margin-top: .32rem;
    }
    .sidebar-label {
        color: #B4C4D0 !important;
        font-size: .69rem;
        text-transform: uppercase;
        letter-spacing: .11em;
        font-weight: 750;
        margin: .72rem 0 .48rem 0;
    }

    /* Bandeau titre et sections. */
    .page-header {
        background: #FFFFFF;
        border: 1px solid #D6E0E7;
        border-top: 4px solid var(--blue);
        border-radius: 12px;
        padding: 1.45rem 1.65rem 1.4rem 1.65rem;
        margin: 0 0 1.35rem 0;
        box-shadow: 0 5px 18px rgba(17, 42, 61, .055);
    }
    .page-kicker {
        color: #245B7A !important;
        font-size: .72rem;
        font-weight: 780;
        letter-spacing: .11em;
        text-transform: uppercase;
        margin-bottom: .5rem;
    }
    .page-title {
        color: #17324D !important;
        font-size: 1.78rem;
        line-height: 1.22;
        font-weight: 780;
        letter-spacing: -.035em;
        margin: 0;
    }
    .page-description {
        color: #4E6273 !important;
        font-size: .96rem;
        line-height: 1.62;
        margin-top: .58rem;
        max-width: 1020px;
    }
    .section-heading {
        color: #17324D !important;
        font-size: 1.16rem;
        font-weight: 760;
        letter-spacing: -.02em;
        margin: .25rem 0 .22rem 0;
    }
    .section-description {
        color: #526779 !important;
        font-size: .87rem;
        line-height: 1.55;
        margin-bottom: .85rem;
    }

    /* Cartes d'indicateurs et de résultats. */
    .metric-card, .content-panel {
        background: #FFFFFF !important;
        border: 1px solid #D7E0E7;
        border-radius: 11px;
        box-shadow: 0 3px 12px rgba(20, 44, 65, .045);
    }
    .metric-card {
        padding: 1.05rem 1.12rem 1.08rem 1.12rem;
        min-height: 122px;
    }
    .metric-label {
        color: #4A6072 !important;
        font-size: .79rem;
        font-weight: 680;
        line-height: 1.42;
        margin-bottom: .48rem;
    }
    .metric-value {
        color: #17324D !important;
        font-size: 1.9rem;
        font-weight: 790;
        line-height: 1.16;
        letter-spacing: -.04em;
        overflow-wrap: anywhere;
    }
    .metric-foot {
        color: #526779 !important;
        font-size: .75rem;
        line-height: 1.45;
        margin-top: .43rem;
    }
    .content-panel { padding: 1.12rem 1.2rem; }
    .status-chip {
        display: inline-block;
        border-radius: 5px;
        padding: .28rem .55rem;
        font-size: .75rem;
        font-weight: 720;
        background: #E9EFF3;
        color: #314B5E !important;
    }
    .status-chip.success { background: #E5F2EC; color: #205D49 !important; }
    .status-chip.warning { background: #F8F0DF; color: #785619 !important; }
    .status-chip.danger { background: #F7E8E9; color: #873A43 !important; }
    .prototype-note {
        background: #EAF0F4 !important;
        border: 1px solid #D2DEE6;
        border-left: 4px solid #557A95;
        border-radius: 8px;
        color: #344E61 !important;
        padding: .85rem 1rem;
        font-size: .84rem;
        line-height: 1.58;
        margin: .8rem 0 1.2rem 0;
    }

    /* Indicateurs Streamlit natifs. */
    div[data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #D7E0E7;
        border-radius: 10px;
        padding: .95rem 1.05rem;
        box-shadow: 0 3px 12px rgba(20, 44, 65, .04);
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] *,
    div[data-testid="stMetricDelta"] {
        color: #4A6072 !important;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        color: #17324D !important;
        font-weight: 760 !important;
    }

    /* Zone principale : libellés de tous les widgets toujours lisibles. */
    [data-testid="stAppViewContainer"] .main [data-testid="stWidgetLabel"],
    [data-testid="stAppViewContainer"] .main [data-testid="stWidgetLabel"] p,
    [data-testid="stAppViewContainer"] .main [data-testid="stWidgetLabel"] label,
    [data-testid="stAppViewContainer"] .main label,
    [data-testid="stAppViewContainer"] .main label p,
    [data-testid="stAppViewContainer"] .main label span {
        color: #263C4D !important;
        font-size: .93rem !important;
        font-weight: 620;
        line-height: 1.4;
    }
    [data-testid="stAppViewContainer"] .main [data-testid="stWidgetLabel"] p {
        font-size: .94rem !important;
        line-height: 1.42;
    }
    [data-testid="stAppViewContainer"] .main input:not([type="checkbox"]):not([type="radio"]),
    [data-testid="stAppViewContainer"] .main textarea {
        font-size: .96rem !important;
    }

    /* Saisie : fond blanc + texte foncé, y compris dans les composants BaseWeb. */
    [data-testid="stAppViewContainer"] .main input:not([type="checkbox"]):not([type="radio"]),
    [data-testid="stAppViewContainer"] .main textarea {
        background: #FFFFFF !important;
        color: #182C3B !important;
        -webkit-text-fill-color: #182C3B !important;
        caret-color: #245B7A !important;
        border-color: #BFCBD5 !important;
    }
    [data-testid="stAppViewContainer"] .main input::placeholder,
    [data-testid="stAppViewContainer"] .main textarea::placeholder {
        color: #687B8B !important;
        -webkit-text-fill-color: #687B8B !important;
        opacity: 1 !important;
    }
    [data-testid="stAppViewContainer"] .main div[data-baseweb="select"] > div {
        background: #FFFFFF !important;
        border-color: #BFCBD5 !important;
        color: #182C3B !important;
    }
    [data-testid="stAppViewContainer"] .main div[data-baseweb="select"] *,
    [data-testid="stAppViewContainer"] .main [data-testid="stSelectbox"] *,
    [data-testid="stAppViewContainer"] .main [data-testid="stMultiSelect"] * {
        color: #182C3B !important;
    }
    [data-testid="stAppViewContainer"] .main [data-baseweb="popover"],
    [data-testid="stAppViewContainer"] .main [data-baseweb="popover"] *,
    [data-testid="stAppViewContainer"] .main ul[role="listbox"],
    [data-testid="stAppViewContainer"] .main ul[role="listbox"] *,
    [data-testid="stAppViewContainer"] .main li[role="option"],
    [data-testid="stAppViewContainer"] .main li[role="option"] * {
        background-color: #FFFFFF !important;
        color: #182C3B !important;
    }
    [data-testid="stAppViewContainer"] .main li[role="option"]:hover,
    [data-testid="stAppViewContainer"] .main li[role="option"][aria-selected="true"] {
        background: #EAF1F6 !important;
    }
    [data-testid="stAppViewContainer"] .main [data-testid="stRadio"] label,
    [data-testid="stAppViewContainer"] .main [data-testid="stRadio"] label p,
    [data-testid="stAppViewContainer"] .main [data-testid="stCheckbox"] label,
    [data-testid="stAppViewContainer"] .main [data-testid="stCheckbox"] label p {
        color: #263C4D !important;
    }
    [data-testid="stAppViewContainer"] .main [data-testid="stSlider"] *,
    [data-testid="stAppViewContainer"] .main [data-testid="stFileUploader"] * {
        color: #263C4D !important;
        box-sizing: border-box !important;
    }
    /* Zone d'import : largeur maîtrisée pour éviter le débordement du bouton. */
    [data-testid="stAppViewContainer"] .main [data-testid="stFileUploader"] {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        overflow-x: clip;
    }
    [data-testid="stAppViewContainer"] .main [data-testid="stFileUploader"] section {
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        flex-wrap: wrap !important;
        gap: .65rem !important;
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        padding: .85rem 1rem !important;
        background: #FFFFFF !important;
        border: 1px dashed #A9BAC7 !important;
        border-radius: 9px !important;
        overflow: hidden;
    }
    [data-testid="stAppViewContainer"] .main [data-testid="stFileUploader"] section > div {
        min-width: 0 !important;
        max-width: 100% !important;
        flex: 1 1 12rem;
    }
    [data-testid="stAppViewContainer"] .main [data-testid="stFileUploader"] button {
        color: #17324D !important;
        border-color: #9EAFBC !important;
        background: #F7FAFC !important;
        max-width: 100% !important;
        min-width: 0 !important;
        white-space: normal !important;
        flex: 0 1 auto;
    }
    [data-testid="stAppViewContainer"] .main [data-testid="stFileUploader"] small,
    [data-testid="stAppViewContainer"] .main [data-testid="stFileUploader"] span,
    [data-testid="stAppViewContainer"] .main [data-testid="stFileUploader"] p {
        max-width: 100% !important;
        overflow-wrap: anywhere;
    }

    /* Formulaires, boutons et états de focus. */
    [data-testid="stForm"] {
        background: #FFFFFF !important;
        border: 1px solid #D7E0E7 !important;
        border-radius: 11px;
        padding: 1.1rem 1.15rem .95rem 1.15rem;
        box-shadow: 0 3px 12px rgba(20, 44, 65, .035);
    }
    [data-testid="stAppViewContainer"] .main button {
        border-radius: 7px !important;
        font-weight: 680 !important;
        min-height: 2.55rem;
        transition: background .15s ease, border-color .15s ease, transform .15s ease;
    }
    [data-testid="stAppViewContainer"] .main button[kind="primary"],
    [data-testid="stAppViewContainer"] .main [data-testid="stBaseButton-primary"] {
        background: #245B7A !important;
        border: 1px solid #245B7A !important;
        color: #FFFFFF !important;
    }
    [data-testid="stAppViewContainer"] .main button[kind="primary"] *,
    [data-testid="stAppViewContainer"] .main [data-testid="stBaseButton-primary"] * {
        color: #FFFFFF !important;
    }
    [data-testid="stAppViewContainer"] .main button[kind="secondary"],
    [data-testid="stAppViewContainer"] .main [data-testid="stBaseButton-secondary"] {
        background: #FFFFFF !important;
        border: 1px solid #9FB0BD !important;
        color: #17324D !important;
    }
    [data-testid="stAppViewContainer"] .main button[kind="secondary"] *,
    [data-testid="stAppViewContainer"] .main [data-testid="stBaseButton-secondary"] * {
        color: #17324D !important;
    }
    [data-testid="stAppViewContainer"] .main button:focus-visible,
    [data-testid="stAppViewContainer"] .main input:focus,
    [data-testid="stAppViewContainer"] .main textarea:focus {
        outline: 3px solid rgba(36, 91, 122, .22) !important;
        outline-offset: 1px;
        border-color: #245B7A !important;
    }
    [data-testid="stAppViewContainer"] .main button:disabled {
        opacity: .55;
        cursor: not-allowed;
    }

    /* Alertes et tableaux. */
    [data-testid="stAlert"] {
        border-radius: 8px;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span {
        color: #263C4D !important;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid #D7E0E7;
        border-radius: 9px;
        overflow: hidden;
        background: #FFFFFF !important;
    }
    [data-testid="stExpander"] {
        background: #FFFFFF !important;
        border: 1px solid #D7E0E7 !important;
        border-radius: 9px;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary p {
        color: #203747 !important;
        font-weight: 650;
    }

    hr { border-color: #DCE4EA !important; margin: 1.35rem 0; }
    .footer-line {
        border-top: 1px solid #D8E1E8;
        padding-top: .9rem;
        color: #526779 !important;
        font-size: .76rem;
        margin-top: 2rem;
    }

    @media (max-width: 900px) {
        .block-container { padding-top: 1rem; padding-left: 1rem; padding-right: 1rem; }
        .page-header { padding: 1.15rem 1.15rem; }
        .page-title { font-size: 1.48rem; }
        .metric-value { font-size: 1.55rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Fonctions d'affichage
# -----------------------------------------------------------------------------
def page_header(title: str, description: str, kicker: str = "INP-HB | CLASSES PRÉPARATOIRES") -> None:
    st.markdown(
        f"""
        <div class="page-header">
          <div class="page-kicker">{kicker}</div>
          <div class="page-title">{title}</div>
          <div class="page-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, description: str | None = None) -> None:
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if description:
        st.markdown(f'<div class="section-description">{description}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, foot: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



# -----------------------------------------------------------------------------
# Chargement des modèles et préparation des données
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models() -> tuple[Any | None, Any | None, str | None]:
    missing = []
    if not MODEL_DEBUT_PATH.exists():
        missing.append("models/modele_debut.joblib")
    if not MODEL_S1_PATH.exists():
        missing.append("models/modele_apres_s1.joblib")
    if missing:
        return None, None, "Fichier(s) de modèle manquant(s) : " + ", ".join(missing)
    try:
        return joblib.load(MODEL_DEBUT_PATH), joblib.load(MODEL_S1_PATH), None
    except Exception as exc:  # noqa: BLE001
        return None, None, f"Impossible de charger les modèles : {exc}"


def build_input_dataframe(values: dict[str, Any], features: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{name: values[name] for name in features}], columns=features)


def get_probabilities(model: Any, data: pd.DataFrame) -> dict[int, float]:
    raw = model.predict_proba(data)[0]
    return {int(label): float(score) for label, score in zip(model.classes_, raw)}


def validate_and_prepare_input(
    data: pd.DataFrame,
    required: list[str],
) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    missing = [column for column in required if column not in data.columns]
    if missing:
        errors.append("Colonnes absentes : " + ", ".join(missing))
        return None, errors, warnings

    model_data = data[required].copy()
    for column in NUMERIC_FEATURES:
        if column in model_data.columns:
            original = model_data[column]
            converted = pd.to_numeric(original, errors="coerce")
            invalid = original.notna() & converted.isna()
            if invalid.any():
                errors.append(f"{column} : {int(invalid.sum())} valeur(s) non numérique(s).")
            model_data[column] = converted

    for column in CATEGORICAL_FEATURES:
        if column in model_data.columns:
            model_data[column] = model_data[column].astype("string").str.strip()

    if "Annee_Cycle" in model_data.columns:
        # Annee_Cycle est une variable catégorielle pour le modèle, mais sa
        # validation doit accepter les différentes représentations d'Excel/CSV :
        # 1, 1.0, "1", "1.0" ou " 1 ". On normalise ensuite en "1" / "2".
        cycle_original = model_data["Annee_Cycle"]
        cycle_text = cycle_original.astype("string").str.strip()
        cycle_numeric = pd.to_numeric(
            cycle_text.str.replace(",", ".", regex=False),
            errors="coerce",
        )
        cycle_missing = cycle_original.isna() | cycle_text.eq("")
        cycle_allowed = cycle_numeric.isin([1, 2]) | cycle_missing

        if not cycle_allowed.all():
            invalid_values = (
                cycle_original.loc[~cycle_allowed]
                .astype("string")
                .dropna()
                .unique()
                .tolist()
            )
            examples = ", ".join(repr(value) for value in invalid_values[:8])
            suffix = "" if len(invalid_values) <= 8 else ", …"
            errors.append(
                "Annee_Cycle doit contenir 1 ou 2. "
                f"Valeur(s) non reconnue(s) : {examples}{suffix}. "
                "Les formats 1, 1.0, '1' et '1.0' sont acceptés."
            )

        # Le modèle a été entraîné avec les variables catégorielles en texte.
        # On conserve donc ce type après avoir fiabilisé la validation.
        model_data["Annee_Cycle"] = cycle_numeric.map({1: "1", 2: "2"}).astype("string")

    range_checks = {
        "Note_Bac_Maths": (0, 20),
        "Note_Bac_Physique": (0, 20),
        "Age_Entree": (15, 30),
        "Moyenne_Colles_S1": (0, 20),
        "Moyenne_Gen_S1": (0, 20),
        "Heures_Absences_S1": (0, 200),
    }
    for column, (low, high) in range_checks.items():
        if column in model_data.columns:
            values = model_data[column]
            invalid = values.notna() & ~values.between(low, high)
            if invalid.any():
                errors.append(f"{column} : les valeurs doivent être comprises entre {low} et {high}.")

    if model_data.isna().any().any():
        warnings.append("Certaines valeurs sont manquantes. Le pipeline du modèle appliquera son mécanisme d'imputation.")

    if errors:
        return None, errors, warnings
    return model_data, errors, warnings


def make_template(after_s1: bool) -> bytes:
    columns = FEATURES_APRES_S1 if after_s1 else FEATURES_DEBUT
    examples = [
        {
            "Filiere_Prepa": "MPSI", "Annee_Cycle": 1, "Serie_Bac": "C",
            "Note_Bac_Maths": 15.2, "Note_Bac_Physique": 14.6, "Age_Entree": 18,
            "Moyenne_Colles_S1": 11.5, "Tendance_Colles": 0.4,
            "Heures_Absences_S1": 4, "Moyenne_Gen_S1": 12.1,
        },
        {
            "Filiere_Prepa": "PCSI", "Annee_Cycle": 1, "Serie_Bac": "D",
            "Note_Bac_Maths": 13.8, "Note_Bac_Physique": 14.1, "Age_Entree": 19,
            "Moyenne_Colles_S1": 8.7, "Tendance_Colles": -0.8,
            "Heures_Absences_S1": 12, "Moyenne_Gen_S1": 9.2,
        },
    ]
    template = pd.DataFrame(examples)[columns]
    template.insert(0, "ID_Etudiant", ["EXEMPLE_001", "EXEMPLE_002"])
    return template.to_csv(index=False).encode("utf-8-sig")


def make_template_excel(after_s1: bool) -> bytes:
    """Construit le modèle d'import au format Excel (.xlsx)."""
    csv_template = pd.read_csv(BytesIO(make_template(after_s1)))
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        csv_template.to_excel(writer, index=False, sheet_name="Promotion")
        worksheet = writer.sheets["Promotion"]
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions
        for column_cells in worksheet.columns:
            max_length = max(len(str(cell.value or "")) for cell in column_cells)
            column_letter = column_cells[0].column_letter
            worksheet.column_dimensions[column_letter].width = min(max(max_length + 3, 14), 28)
    return buffer.getvalue()


def add_predictions(input_df: pd.DataFrame, model: Any, model_data: pd.DataFrame) -> pd.DataFrame:
    predictions = model.predict(model_data).astype(int)
    probability_matrix = model.predict_proba(model_data)
    class_indices = {int(label): index for index, label in enumerate(model.classes_)}

    output = input_df.copy().reset_index(drop=True)
    if "ID_Etudiant" not in output.columns:
        output.insert(0, "ID_Etudiant", [f"LIGNE_{i + 1:04d}" for i in range(len(output))])

    output["Statut_Predit_Code"] = predictions
    output["Statut_Predit"] = [TARGET_LABELS[int(code)] for code in predictions]
    output["Score_Passage"] = probability_matrix[:, class_indices[0]]
    output["Score_Rattrapage"] = probability_matrix[:, class_indices[1]]
    output["Score_Abandon"] = probability_matrix[:, class_indices[2]]
    output["Score_Risque"] = output["Score_Rattrapage"] + output["Score_Abandon"]
    return output


def plotly_layout(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=52, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color="#344B5D", size=14),
        title=dict(font=dict(size=17, color="#17324D"), x=0.02, xanchor="left"),
        legend=dict(font=dict(size=13, color="#344B5D"), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#17324D", font_color="white"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#DDE5EA", tickfont=dict(size=12, color="#344B5D"))
    fig.update_yaxes(gridcolor="#E7EDF1", zeroline=False, tickfont=dict(size=12, color="#344B5D"))
    return fig


# -----------------------------------------------------------------------------
# Écrans de diagnostic individuel
# -----------------------------------------------------------------------------
def show_prediction(model: Any, data: pd.DataFrame, moment: str) -> None:
    predicted = int(model.predict(data)[0])
    probabilities = get_probabilities(model, data)
    total_risk = probabilities.get(1, 0.0) + probabilities.get(2, 0.0)

    st.divider()
    section_heading("Résultat du diagnostic", "Estimation calculée à partir des informations saisies.")

    color_class = "success" if predicted == 0 else ("warning" if predicted == 1 else "danger")
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown(
            f"""
            <div class="content-panel" style="height:100%">
              <div class="metric-label">Situation la plus probable</div>
              <div style="font-size:1.45rem;font-weight:750;color:#17324D;line-height:1.35;margin:.35rem 0 .55rem 0">{TARGET_LABELS[predicted]}</div>
              <span class="status-chip {color_class}">{'Situation favorable' if predicted == 0 else ('Suivi à prévoir' if predicted == 1 else 'Examen prioritaire')}</span>
              <div class="metric-foot" style="margin-top:.65rem">Résultat du modèle pour le scénario : {moment}.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        metric_card("Score cumulé de difficulté", f"{total_risk:.1%}", "Somme des scores rattrapage et abandon")

    chart = pd.DataFrame({
        "Situation": [TARGET_LABELS[k] for k in [0, 1, 2]],
        "Score": [probabilities.get(k, 0.0) for k in [0, 1, 2]],
    })
    fig = px.bar(
        chart,
        x="Situation",
        y="Score",
        color="Situation",
        color_discrete_map=TARGET_COLORS,
        text=chart["Score"].map(lambda value: f"{value:.1%}"),
        range_y=[0, 1],
        title="Scores estimés par situation",
        category_orders={"Situation": TARGET_ORDER},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(tickformat=".0%", title="Score estimé")
    fig.update_xaxes(title="")
    st.plotly_chart(plotly_layout(fig, 330), use_container_width=True)

    conseils = {
        0: (
            "Profil actuellement favorable",
            "Le profil présente une situation plutôt favorable selon les informations renseignées. "
            "L'objectif est de maintenir cette dynamique : poursuivre le travail régulier, conserver "
            "de bonnes habitudes et surveiller les résultats au fil du semestre."
        ),
        1: (
            "Points de vigilance à examiner",
            "Certains éléments du profil méritent une attention particulière. Il est utile d'identifier "
            "les matières les plus fragiles, d'échanger avec l'étudiant sur ses difficultés et de définir "
            "un plan de progression concret : révisions ciblées, exercices supplémentaires et suivi régulier."
        ),
        2: (
            "Accompagnement individualisé recommandé",
            "Le profil appelle une vérification attentive de la situation. Un échange avec l'étudiant "
            "permettra de comprendre les difficultés éventuelles (résultats, assiduité, adaptation ou "
            "situation personnelle), puis de proposer un accompagnement adapté. Ne pas conclure sur la "
            "base de ce résultat seul."
        ),
    }
    conseil_titre, conseil_texte = conseils[predicted]
    st.markdown(
        f"""
        <div class="content-panel" style="margin-top:1.1rem;border-left:5px solid #315F82">
          <div class="section-heading">Conseil pour ce profil</div>
          <div style="font-size:1.02rem;font-weight:700;color:#17324D;margin:.35rem 0 .45rem 0">{conseil_titre}</div>
          <div style="font-size:.98rem;line-height:1.65;color:#344B5D">{conseil_texte}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def individual_page(model: Any, after_s1: bool) -> None:
    title = "Diagnostic après le premier semestre" if after_s1 else "Diagnostic au début de l'année"
    description = (
        "Renseignez les résultats du premier semestre pour actualiser l'estimation du parcours académique."
        if after_s1 else
        "Établissez un premier diagnostic à partir des informations disponibles à l'entrée en classes préparatoires."
    )
    page_header(title, description)

    if not after_s1:
        st.info("Pour les étudiants de deuxième année, les résultats de première année ne sont pas intégrés à cette version du diagnostic.")

    st.caption("Renseignez les informations demandées. Les champs de notes sont exprimés sur 20.")
    with st.container(border=True):
        section_heading("1. Informations à l'entrée")
        col1, col2 = st.columns(2, gap="large")
        with col1:
            filiere = st.selectbox("Filière préparatoire", FILIERE_OPTIONS, key=f"filiere_{'s1' if after_s1 else 'debut'}")
            annee_cycle = st.selectbox("Année du cycle", [1, 2], format_func=lambda value: f"Année {value}", key=f"annee_{'s1' if after_s1 else 'debut'}")
            serie_options = SERIE_OPTIONS_BY_FILIERE[filiere]
            serie_bac = st.selectbox("Série du baccalauréat", serie_options, key=f"serie_{'s1' if after_s1 else 'debut'}")
        with col2:
            age = st.number_input("Âge à l'entrée", min_value=15, max_value=30, value=18, step=1, key=f"age_{'s1' if after_s1 else 'debut'}")
            note_maths = st.number_input("Note du Bac en mathématiques /20", min_value=0.0, max_value=20.0, value=14.0, step=0.1, key=f"maths_{'s1' if after_s1 else 'debut'}")
            note_physique = st.number_input("Note du Bac en physique /20", min_value=0.0, max_value=20.0, value=14.0, step=0.1, key=f"physique_{'s1' if after_s1 else 'debut'}")

        values: dict[str, Any] = {
            "Filiere_Prepa": filiere,
            "Annee_Cycle": int(annee_cycle),
            "Serie_Bac": serie_bac,
            "Note_Bac_Maths": float(note_maths),
            "Note_Bac_Physique": float(note_physique),
            "Age_Entree": int(age),
        }

        if after_s1:
            st.divider()
            section_heading("2. Résultats du premier semestre")
            col4, col5 = st.columns(2, gap="large")
            with col4:
                moyenne_colles = st.number_input("Moyenne des colles /20", min_value=0.0, max_value=20.0, value=11.0, step=0.1, key="colles_s1")
                tendance_colles = st.number_input(
                    "Évolution des résultats aux colles",
                    min_value=-10.0,
                    max_value=10.0,
                    value=0.0,
                    step=0.1,
                    help="Valeur positive : progression. Valeur négative : baisse.",
                    key="tendance_colles_s1",
                )
            with col5:
                absences = st.number_input("Heures d'absence", min_value=0, max_value=200, value=4, step=4, key="absences_s1")
                moyenne_s1 = st.number_input("Moyenne générale du semestre /20", min_value=0.0, max_value=20.0, value=11.0, step=0.1, key="moyenne_s1")
            values.update({
                "Moyenne_Colles_S1": float(moyenne_colles),
                "Tendance_Colles": float(tendance_colles),
                "Heures_Absences_S1": int(absences),
                "Moyenne_Gen_S1": float(moyenne_s1),
            })

        submitted = st.button("Effectuer le diagnostic", type="primary", use_container_width=True, key=f"run_{'s1' if after_s1 else 'debut'}")

    if submitted:
        features = FEATURES_APRES_S1 if after_s1 else FEATURES_DEBUT
        data = build_input_dataframe(values, features)
        show_prediction(model, data, "Après le premier semestre" if after_s1 else "Début d'année")


# -----------------------------------------------------------------------------
# Analyse d'une promotion : tableau de bord
# -----------------------------------------------------------------------------
def read_uploaded_file(uploaded: Any) -> pd.DataFrame | None:
    """Lit un fichier CSV ou Excel et normalise les noms de colonnes.

    Pour les classeurs Excel contenant plusieurs feuilles, la première feuille
    est utilisée automatiquement afin de conserver un import simple.
    """
    extension = Path(getattr(uploaded, "name", "")).suffix.lower()

    try:
        uploaded.seek(0)
        if extension == ".csv":
            # sep=None permet de reconnaître les CSV séparés par virgule ou point-virgule.
            last_error: Exception | None = None
            for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                try:
                    uploaded.seek(0)
                    dataframe = pd.read_csv(
                        uploaded,
                        encoding=encoding,
                        sep=None,
                        engine="python",
                    )
                    break
                except (UnicodeDecodeError, pd.errors.ParserError) as exc:
                    last_error = exc
            else:
                raise last_error or ValueError("Format CSV non reconnu.")
        elif extension == ".xlsx":
            uploaded.seek(0)
            dataframe = pd.read_excel(uploaded, sheet_name=0, engine="openpyxl")
        elif extension == ".xls":
            uploaded.seek(0)
            dataframe = pd.read_excel(uploaded, sheet_name=0, engine="xlrd")
        else:
            raise ValueError("Format non pris en charge. Utilisez un fichier .csv, .xlsx ou .xls.")

        # Supprime les espaces parasites et le BOM qui peuvent empêcher
        # la reconnaissance exacte des colonnes attendues par le modèle.
        cleaned_columns = []
        for index, column in enumerate(dataframe.columns, start=1):
            name = str(column).replace("\ufeff", "").strip()
            cleaned_columns.append(name if name and name.lower() != "nan" else f"Colonne_{index}")
        dataframe.columns = cleaned_columns

        duplicated = dataframe.columns[dataframe.columns.duplicated()].tolist()
        if duplicated:
            raise ValueError(
                "Le fichier contient des noms de colonnes en double après nettoyage : "
                + ", ".join(map(str, sorted(set(duplicated))))
            )
        return dataframe

    except ImportError as exc:
        missing_engine = "openpyxl" if extension == ".xlsx" else "xlrd"
        st.error(
            f"Le lecteur Excel '{missing_engine}' n'est pas installé. "
            "Installez les dépendances du projet avec : pip install -r requirements-app.txt."
        )
        return None
    except Exception as exc:  # noqa: BLE001
        st.error(f"Lecture du fichier impossible : {exc}")
        return None


def promotion_dashboard(model_debut: Any, model_s1: Any) -> None:
    page_header(
        "Analyse d'une promotion",
        "Vue d'ensemble des résultats estimés, comparaison des filières et repérage des étudiants nécessitant un examen pédagogique.",
        "INP-HB | TABLEAU DE BORD PÉDAGOGIQUE",
    )

    setup_cols = st.columns([1.35, 0.85], gap="large")
    with setup_cols[0]:
        moment = st.radio(
            "Moment du diagnostic",
            ["Début d'année", "Après le premier semestre"],
            horizontal=True,
        )
    after_s1 = moment == "Après le premier semestre"
    required = FEATURES_APRES_S1 if after_s1 else FEATURES_DEBUT
    with setup_cols[1]:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        template_cols = st.columns(2, gap="small")
        with template_cols[0]:
            st.download_button(
                "Modèle CSV",
                data=make_template(after_s1),
                file_name="modele_import_promotion.csv",
                mime="text/csv",
                use_container_width=True,
                help="Télécharger un modèle au format CSV.",
            )
        with template_cols[1]:
            st.download_button(
                "Modèle Excel",
                data=make_template_excel(after_s1),
                file_name="modele_import_promotion.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                help="Télécharger un modèle au format Excel.",
            )

    # Une ancienne analyse ne doit pas rester affichée si l'utilisateur change de moment.
    saved_moment = st.session_state.get("promotion_moment")
    if saved_moment is not None and saved_moment != moment:
        for state_key in ["promotion_output", "promotion_raw", "promotion_moment", "promotion_warnings", "promotion_source"]:
            st.session_state.pop(state_key, None)

    st.markdown("<div class='section-description'>Importez un fichier CSV ou Excel contenant une ligne par étudiant. Le modèle doit correspondre au moment de diagnostic sélectionné.</div>", unsafe_allow_html=True)
    with st.form("promotion_import_form"):
        uploaded = st.file_uploader(
            "Fichier de la promotion (CSV ou Excel)",
            type=["csv", "xlsx", "xls"],
            help=(
                "Formats acceptés : .csv, .xlsx et .xls. Une ligne par étudiant. "
                "Pour Excel, la première feuille est lue. ID_Etudiant est facultatif. "
                "Statut_Final, s'il existe, est réservé à l'évaluation rétrospective."
            ),
        )
        submitted = st.form_submit_button("Charger et analyser la promotion", type="primary", use_container_width=True)

    if submitted:
        if uploaded is None:
            st.error("Sélectionnez un fichier CSV ou Excel avant de lancer l'analyse.")
        else:
            raw_df = read_uploaded_file(uploaded)
            if raw_df is not None:
                if raw_df.empty:
                    st.error("Le fichier ne contient aucune observation.")
                else:
                    model = model_s1 if after_s1 else model_debut
                    model_data, errors, warnings = validate_and_prepare_input(raw_df, required)
                    if errors:
                        for error in errors:
                            st.error(error)
                    else:
                        try:
                            with st.spinner("Calcul des résultats pour la promotion…"):
                                output = add_predictions(raw_df, model, model_data)
                            st.session_state["promotion_output"] = output
                            st.session_state["promotion_raw"] = raw_df
                            st.session_state["promotion_moment"] = moment
                            st.session_state["promotion_warnings"] = warnings
                            st.session_state["promotion_source"] = uploaded.name
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Le calcul des prédictions a échoué : {exc}")

    output = st.session_state.get("promotion_output")
    if output is None:
        st.markdown(
            """
            <div class="content-panel" style="margin-top:1rem">
              <div class="section-heading">Commencer une analyse</div>
              <div class="section-description" style="margin-bottom:0">
                Téléchargez le modèle CSV, complétez-le avec les informations de la promotion, puis importez le fichier pour obtenir les indicateurs et les analyses.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    moment_saved = st.session_state.get("promotion_moment", "Début d'année")
    warnings = st.session_state.get("promotion_warnings", [])
    source_name = st.session_state.get("promotion_source", "fichier importé")
    if moment_saved == "Après le premier semestre":
        after_s1_saved = True
    else:
        after_s1_saved = False

    for warning in warnings:
        st.warning(warning)

    st.markdown(
        f"<div class='section-description'>Fichier analysé : <strong>{source_name}</strong> · Moment : <strong>{moment_saved}</strong> · {len(output):,} étudiants</div>",
        unsafe_allow_html=True,
    )

    # Filtres
    section_heading("Périmètre de l'analyse", "Les indicateurs et graphiques se mettent à jour selon les filtres sélectionnés.")
    filter_cols = st.columns(3)
    selected_filiere: list[str] | None = None
    selected_cycle: list[Any] | None = None
    selected_serie: list[str] | None = None
    if "Filiere_Prepa" in output.columns:
        with filter_cols[0]:
            options = sorted(output["Filiere_Prepa"].dropna().astype(str).unique().tolist())
            selected_filiere = st.multiselect("Filière", options, default=options)
    if "Annee_Cycle" in output.columns:
        with filter_cols[1]:
            options = sorted(output["Annee_Cycle"].dropna().unique().tolist())
            selected_cycle = st.multiselect("Année du cycle", options, default=options)
    if "Serie_Bac" in output.columns:
        with filter_cols[2]:
            options = sorted(output["Serie_Bac"].dropna().astype(str).unique().tolist())
            selected_serie = st.multiselect("Série du Bac", options, default=options)

    filtered = output.copy()
    if selected_filiere is not None:
        filtered = filtered[filtered["Filiere_Prepa"].astype(str).isin(selected_filiere)]
    if selected_cycle is not None:
        filtered = filtered[filtered["Annee_Cycle"].isin(selected_cycle)]
    if selected_serie is not None:
        filtered = filtered[filtered["Serie_Bac"].astype(str).isin(selected_serie)]

    if filtered.empty:
        st.warning("Aucun étudiant ne correspond aux filtres sélectionnés.")
        return

    # Seuil d'examen humain
    control_col1, control_col2 = st.columns([1, 2])
    with control_col1:
        threshold = st.slider(
            "Seuil de repérage",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Seuil de travail destiné à organiser l'examen des dossiers. Il ne s'agit pas d'une décision académique validée.",
        )
    with control_col2:
        st.caption("Un étudiant est placé dans la liste de suivi lorsque la somme des scores rattrapage et abandon atteint le seuil choisi.")

    filtered = filtered.copy()
    filtered["A_examiner"] = filtered["Score_Risque"] >= threshold
    filtered["Niveau_Suivi"] = np.select(
        [filtered["Score_Risque"] >= threshold, filtered["Score_Risque"] >= threshold * 0.65],
        ["À examiner", "À surveiller"],
        default="Pas de signal prioritaire",
    )

    n_students = len(filtered)
    n_alerts = int(filtered["A_examiner"].sum())
    rate_alerts = n_alerts / n_students
    mean_risk = float(filtered["Score_Risque"].mean())
    n_passage = int((filtered["Statut_Predit_Code"] == 0).sum())
    n_remedial = int((filtered["Statut_Predit_Code"] == 1).sum())
    n_dropout = int((filtered["Statut_Predit_Code"] == 2).sum())

    section_heading("Indicateurs clés", "Synthèse calculée sur la sélection courante.")
    kpis = st.columns(4)
    with kpis[0]:
        metric_card("Étudiants analysés", f"{n_students:,}".replace(",", " "), "Effectif du périmètre sélectionné")
    with kpis[1]:
        metric_card("Situation favorable", f"{n_passage:,}".replace(",", " "), f"{n_passage / n_students:.1%} de l'effectif")
    with kpis[2]:
        metric_card("Situations à risque", f"{n_remedial + n_dropout:,}".replace(",", " "), f"{(n_remedial + n_dropout) / n_students:.1%} de l'effectif")
    with kpis[3]:
        metric_card("Dossiers à examiner", f"{n_alerts:,}".replace(",", " "), f"Seuil de repérage : {threshold:.0%}")

    # Graphiques principaux
    st.divider()
    section_heading("Répartition des situations estimées", "Lecture globale des résultats produits par le modèle.")
    col1, col2 = st.columns([0.95, 1.35])

    counts = (
        filtered["Statut_Predit"]
        .value_counts()
        .reindex(TARGET_ORDER, fill_value=0)
        .rename_axis("Situation")
        .reset_index(name="Effectif")
    )
    with col1:
        fig_status = px.pie(
            counts,
            names="Situation",
            values="Effectif",
            hole=0.68,
            color="Situation",
            color_discrete_map=TARGET_COLORS,
            category_orders={"Situation": TARGET_ORDER},
        )
        fig_status.update_traces(
            textposition="outside",
            texttemplate="%{label}<br>%{percent:.1%}",
            hovertemplate="%{label}<br>Effectif : %{value}<extra></extra>",
        )
        fig_status.update_layout(
            showlegend=False,
            annotations=[dict(
                text=f"{n_students:,}<br><span style='font-size:11px'>étudiants</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=20, color="#17324D"),
            )],
        )
        st.plotly_chart(plotly_layout(fig_status, 365), use_container_width=True)

    with col2:
        if "Filiere_Prepa" in filtered.columns:
            by_track = pd.crosstab(
                filtered["Filiere_Prepa"],
                filtered["Statut_Predit"],
                normalize="index",
            ) * 100
            by_track = by_track.reindex(columns=TARGET_ORDER, fill_value=0).reset_index()
            by_track = by_track.melt(
                id_vars="Filiere_Prepa",
                var_name="Situation",
                value_name="Part",
            )
            fig_track = px.bar(
                by_track,
                x="Filiere_Prepa",
                y="Part",
                color="Situation",
                barmode="stack",
                text=by_track["Part"].map(lambda value: f"{value:.0f}%" if value >= 8 else ""),
                color_discrete_map=TARGET_COLORS,
                category_orders={"Situation": TARGET_ORDER},
                title="Répartition des situations par filière",
                labels={"Filiere_Prepa": "Filière", "Part": "Part des étudiants (%)"},
            )
            fig_track.update_layout(legend_title_text="Situation estimée")
            fig_track.update_yaxes(range=[0, 100], ticksuffix="%")
            st.plotly_chart(plotly_layout(fig_track, 365), use_container_width=True)

    # Risque et résultats académiques
    st.divider()
    section_heading("Lecture des scores de risque", "Le score de risque correspond à la somme des scores rattrapage et abandon.")
    col3, col4 = st.columns(2)
    with col3:
        fig_risk = px.histogram(
            filtered,
            x="Score_Risque",
            nbins=25,
            color_discrete_sequence=["#315F82"],
            title="Distribution des scores de risque",
            labels={"Score_Risque": "Score de risque", "count": "Étudiants"},
        )
        fig_risk.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#B6535A",
            annotation_text=f"Seuil {threshold:.0%}",
            annotation_position="top right",
        )
        fig_risk.update_xaxes(tickformat=".0%", title="Score de risque")
        st.plotly_chart(plotly_layout(fig_risk, 340), use_container_width=True)

    with col4:
        performance_col = "Moyenne_Gen_S1" if after_s1_saved else "Note_Bac_Maths"
        if performance_col in filtered.columns:
            fig_box = px.box(
                filtered,
                x="Statut_Predit",
                y=performance_col,
                color="Statut_Predit",
                color_discrete_map=TARGET_COLORS,
                category_orders={"Statut_Predit": TARGET_ORDER},
                title="Niveau académique selon la situation estimée",
                labels={performance_col: "Note sur 20", "Statut_Predit": "Situation estimée"},
            )
            fig_box.update_layout(showlegend=False)
            st.plotly_chart(plotly_layout(fig_box, 340), use_container_width=True)

    # Tableau priorisé
    st.divider()
    section_heading("Étudiants à examiner", "Cette liste sert à organiser une vérification pédagogique. Elle ne constitue pas une décision sur le parcours de l'étudiant.")
    watchlist = filtered[filtered["A_examiner"]].copy().sort_values(
        ["Score_Risque", "Score_Abandon"], ascending=False
    )
    if watchlist.empty:
        st.info("Aucun dossier ne dépasse le seuil de repérage sélectionné.")
    else:
        st.markdown(
            f"<div class='section-description'>{len(watchlist):,} dossier(s) à examiner selon le seuil courant.</div>",
            unsafe_allow_html=True,
        )
        display_cols = [column for column in [
            "ID_Etudiant", "Filiere_Prepa", "Annee_Cycle", "Serie_Bac",
            "Moyenne_Gen_S1", "Moyenne_Bac_Maths", "Heures_Absences_S1",
            "Statut_Predit", "Score_Rattrapage", "Score_Abandon", "Score_Risque",
        ] if column in watchlist.columns]
        formats = {
            "Score_Rattrapage": "{:.1%}",
            "Score_Abandon": "{:.1%}",
            "Score_Risque": "{:.1%}",
            "Moyenne_Gen_S1": "{:.2f}",
            "Moyenne_Bac_Maths": "{:.2f}",
        }
        st.dataframe(
            watchlist[display_cols].style.format(formats, na_rep="—"),
            use_container_width=True,
            hide_index=True,
            height=360,
        )

    # Comparaison rétrospective si statut connu
    if "Statut_Final" in filtered.columns:
        st.divider()
        with st.expander("Évaluation rétrospective", expanded=False):
            st.caption("Cette comparaison est réservée aux fichiers contenant un statut déjà connu. La colonne Statut_Final n'est jamais transmise au modèle.")
            actual = pd.to_numeric(filtered["Statut_Final"], errors="coerce")
            valid = actual.isin([0, 1, 2])
            if valid.sum() == 0:
                st.info("Aucun statut exploitable dans le fichier.")
            else:
                from sklearn.metrics import classification_report, confusion_matrix
                y_true = actual[valid].astype(int)
                y_pred = filtered.loc[valid, "Statut_Predit_Code"].astype(int)
                report = classification_report(
                    y_true,
                    y_pred,
                    labels=[0, 1, 2],
                    target_names=["Passage", "Rattrapage", "Abandon"],
                    output_dict=True,
                    zero_division=0,
                )
                eval_cols = st.columns(3)
                eval_cols[0].metric("Exactitude", f"{report['accuracy']:.1%}")
                eval_cols[1].metric("F1 macro", f"{report['macro avg']['f1-score']:.1%}")
                eval_cols[2].metric("Dossiers comparés", f"{int(valid.sum()):,}")
                st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
                cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale=[[0, "#F4F7F9"], [1, "#315F82"]],
                    x=["Passage", "Rattrapage", "Abandon"],
                    y=["Passage", "Rattrapage", "Abandon"],
                    labels={"x": "Situation estimée", "y": "Situation connue", "color": "Effectif"},
                    title="Matrice de confusion",
                )
                st.plotly_chart(plotly_layout(fig_cm, 340), use_container_width=True)

    # Exports
    st.divider()
    section_heading("Exporter les résultats", "Téléchargez le fichier de suivi complet ou la liste des dossiers à examiner.")
    out_cols = st.columns(2)
    with out_cols[0]:
        st.download_button(
            "Télécharger toutes les prédictions",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="analyse_promotion_inphb.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with out_cols[1]:
        st.download_button(
            "Télécharger les dossiers à examiner",
            data=watchlist.to_csv(index=False).encode("utf-8-sig"),
            file_name="dossiers_a_examiner_inphb.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=watchlist.empty,
        )

    with st.expander("Consulter l'ensemble des résultats"):
        st.dataframe(filtered, use_container_width=True, hide_index=True, height=360)



# -----------------------------------------------------------------------------
# Point d'entrée
# -----------------------------------------------------------------------------
def main() -> None:
    model_debut, model_s1, load_error = load_models()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-block">
              <div class="brand-name">INP-HB</div>
              <div class="brand-subtitle">Classes préparatoires<br>Suivi et analyse académique</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown('<div class="sidebar-label">Navigation</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation principale",
            [
                "Analyse d'une promotion",
                "Diagnostic individuel — Début d'année",
                "Diagnostic individuel — Après S1",
            ],
            label_visibility="collapsed",
        )
        st.divider()

    if load_error:
        page_header(
            "Suivi académique des classes préparatoires",
            "Outil de diagnostic et d'analyse des situations académiques.",
        )
        st.error(load_error)
        st.markdown(
            "Placez les deux fichiers de modèles exportés depuis le notebook de modélisation dans le dossier `models/` du projet, puis relancez l'application."
        )
        st.code(
            "models/\n├── modele_debut.joblib\n└── modele_apres_s1.joblib",
            language="text",
        )
        st.stop()

    if page == "Diagnostic individuel — Début d'année":
        individual_page(model_debut, after_s1=False)
    elif page == "Diagnostic individuel — Après S1":
        individual_page(model_s1, after_s1=True)
    else:
        promotion_dashboard(model_debut, model_s1)



if __name__ == "__main__":
    main()
