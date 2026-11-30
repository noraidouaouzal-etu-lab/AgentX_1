"""Interface client SaaS pour AgentX Legal — Intelligence Contractuelle."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from legal_rag import analyser_clause
from legal_rag.config import get_settings
from legal_rag.evaluation import DEFAULT_BENCHMARK_CASES, evaluate_retrieval
from legal_rag.indexer import ChromaIndexer
from legal_rag.research_agent import LegalResearchAgent
from legal_rag.retriever import LegalRetriever

JURISDICTION_LABELS = {
    "Maroc — Droit marocain": "MA",
    "France — Droit français": "FR",
    "Non spécifiée": "unknown",
}
JURISDICTION_BY_CODE = {v: k for k, v in JURISDICTION_LABELS.items()}

LANGUAGE_LABELS = {
    "Français": "fr",
    "Anglais": "en",
    "Non spécifiée": "unknown",
}
LANGUAGE_BY_CODE = {v: k for k, v in LANGUAGE_LABELS.items()}

RISK_LABELS = {
    "Élevé": "HIGH",
    "Moyen": "MEDIUM",
    "Faible": "LOW",
}
RISK_BY_CODE = {v: k for k, v in RISK_LABELS.items()}

SOURCE_TYPE_LABELS = {
    "legal_text": "Texte officiel",
    "benchmark_dataset": "Référence comparative",
    "unknown": "Document archivé",
}

PRESETS: dict[str, dict] = {
    "Contrat de bail — Résiliation immédiate sans préavis": {
        "contract_id": "contrat_bail_01",
        "clause_id": "clause_resiliation",
        "title": "Résiliation pour non-paiement",
        "clause_type": "Résiliation",
        "page": 2,
        "page_end": 2,
        "text": (
            "En cas de retard de paiement du loyer, le bailleur peut résilier "
            "immédiatement le contrat sans préavis ni mise en demeure."
        ),
        "risk_level": "HIGH",
        "reason": "Résiliation unilatérale immédiate sans mise en demeure préalable",
        "risk_indicators": ["unbalanced_obligation", "missing_notice_period"],
        "language": "fr",
        "jurisdiction": "MA",
    },
    "Prestation de services — Exonération totale de responsabilité": {
        "contract_id": "contrat_services_02",
        "clause_id": "clause_responsabilite",
        "title": "Limitation de responsabilité",
        "clause_type": "Responsabilité",
        "page": 5,
        "page_end": 5,
        "text": (
            "Le prestataire est entièrement exonéré de toute responsabilité, "
            "même en cas de faute lourde ou de dol, pour tout dommage causé au client."
        ),
        "risk_level": "HIGH",
        "reason": "Clause abusive excluant la responsabilité en cas de faute lourde ou dol",
        "risk_indicators": ["unbalanced_obligation"],
        "language": "fr",
        "jurisdiction": "MA",
    },
    "Contrat international — Pénalités de retard (Droit français)": {
        "contract_id": "contrat_intl_03",
        "clause_id": "clause_paiement",
        "title": "Facturation et pénalités de retard",
        "clause_type": "Paiement",
        "page": 1,
        "page_end": 1,
        "text": (
            "Un acompte de 30 % est facturé à la signature. Les factures sont "
            "payables à 30 jours. Tout retard entraîne des pénalités de 12,40 % par an."
        ),
        "risk_level": "LOW",
        "reason": "Vérification de conformité réglementaire",
        "risk_indicators": [],
        "language": "fr",
        "jurisdiction": "FR",
    },
}

st.set_page_config(
    page_title="AgentX Legal — Intelligence Contractuelle",
    page_icon="⚖️",
    layout="wide",
)

st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(99, 102, 241, 0.12) 0%, transparent 40%),
            radial-gradient(circle at 92% 10%, rgba(14, 165, 233, 0.12) 0%, transparent 38%),
            linear-gradient(180deg, #F8FAFC 0%, #EFF6FF 100%);
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E1B4B 65%, #172554 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    .sidebar-brand {
        background: linear-gradient(135deg, rgba(99,102,241,0.22), rgba(14,165,233,0.18));
        border: 1px solid rgba(129, 140, 248, 0.35);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin-bottom: 1rem;
    }
    .sidebar-stat {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
    }
    @keyframes gradientFlow {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .hero-banner {
        background: linear-gradient(-45deg, #0F172A, #1E1B4B, #1D4ED8, #0284C7);
        background-size: 300% 300%;
        animation: gradientFlow 12s ease infinite;
        padding: 2.2rem 2.5rem;
        border-radius: 20px;
        color: #FFFFFF;
        margin-bottom: 1.4rem;
        box-shadow: 0 20px 40px rgba(30, 27, 75, 0.22);
        border: 1px solid rgba(255, 255, 255, 0.16);
    }
    .hero-top {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-bottom: 0.85rem;
    }
    .pill {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #FFFFFF;
        padding: 0.28rem 0.8rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .pill-emerald {
        background: rgba(16, 185, 129, 0.22);
        border-color: rgba(52, 211, 153, 0.55);
        color: #A7F3D0;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.025em;
    }
    .hero-sub {
        font-size: 1rem;
        color: #E0E7FF;
        margin-top: 0.45rem;
        margin-bottom: 0;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1rem;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(10px);
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 24px rgba(37, 99, 235, 0.10);
    }
    .kpi-accent-1 { border-top: 4px solid #4F46E5; }
    .kpi-accent-2 { border-top: 4px solid #0EA5E9; }
    .kpi-accent-3 { border-top: 4px solid #10B981; }
    .kpi-accent-4 { border-top: 4px solid #F59E0B; }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 800;
        color: #0F172A;
        margin-top: 0.25rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.15rem;
    }
    button[data-baseweb="tab"] {
        background-color: #FFFFFF !important;
        border-radius: 12px !important;
        padding: 0.55rem 1.2rem !important;
        margin-right: 0.55rem !important;
        border: 1px solid #E2E8F0 !important;
        color: #334155 !important;
        font-weight: 700 !important;
        transition: all 0.2s ease !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #4F46E5 0%, #0284C7 100%) !important;
        color: #FFFFFF !important;
        border-color: transparent !important;
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.28);
    }
    div[data-baseweb="tab-highlight"] {
        display: none !important;
    }
    .clause-card {
        background: #FFFFFF;
        padding: 1.4rem 1.55rem;
        border-radius: 16px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
        line-height: 1.65;
        color: #1E293B;
    }
    .card-original {
        border-top: 5px solid #EF4444;
        background: linear-gradient(180deg, #FEF2F2 0%, #FFFFFF 30%);
    }
    .card-revision {
        border-top: 5px solid #10B981;
        background: linear-gradient(180deg, #ECFDF5 0%, #FFFFFF 30%);
    }
    .card-explanation {
        border-left: 5px solid #4F46E5;
        background: linear-gradient(90deg, #EEF2FF 0%, #FFFFFF 18%);
    }
    .card-label {
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #475569;
        margin-bottom: 0.6rem;
    }
    .status-ok {
        background: linear-gradient(90deg, #10B981 0%, #059669 100%);
        color: #FFFFFF;
        padding: 0.85rem 1.25rem;
        border-radius: 14px;
        font-weight: 700;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 20px rgba(16, 185, 129, 0.22);
    }
    .status-warn {
        background: linear-gradient(90deg, #F59E0B 0%, #D97706 100%);
        color: #FFFFFF;
        padding: 0.85rem 1.25rem;
        border-radius: 14px;
        font-weight: 700;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 20px rgba(245, 158, 11, 0.22);
    }
    .source-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0EA5E9;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    .score-bar-bg {
        background: #E2E8F0;
        border-radius: 999px;
        height: 8px;
        width: 100%;
        margin: 0.45rem 0 0.6rem 0;
        overflow: hidden;
    }
    .score-bar-fill {
        background: linear-gradient(90deg, #4F46E5 0%, #0EA5E9 55%, #10B981 100%);
        height: 100%;
        border-radius: 999px;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4F46E5 0%, #0284C7 100%);
        border: none;
        color: #FFFFFF;
        font-weight: 700;
        border-radius: 12px;
        padding: 0.7rem 1.8rem;
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.30);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 24px rgba(79, 70, 229, 0.38);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

settings = get_settings()
try:
    nb_chunks = ChromaIndexer().count()
except Exception:
    nb_chunks = 0

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-top">
            <span class="pill pill-emerald">● SYSTÈME OPÉRATIONNEL</span>
            <span class="pill">DROIT DES OBLIGATIONS &amp; CONTRATS</span>
            <span class="pill">{nb_chunks:,} ARTICLES INDEXÉS</span>
        </div>
        <p class="hero-title">⚖️ AgentX Legal — Assistant Juridique Intelligent</p>
        <p class="hero-sub">
            Analyse des risques contractuels, recherche documentaire certifiée et rédaction assistée de clauses conformes
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card kpi-accent-1">
            <div class="kpi-label">Corpus Juridique</div>
            <div class="kpi-value">{nb_chunks:,} articles</div>
            <div class="kpi-sub">D.O.C. Marocain officiel</div>
        </div>
        <div class="kpi-card kpi-accent-2">
            <div class="kpi-label">Précision Sémantique</div>
            <div class="kpi-value">Multilingue</div>
            <div class="kpi-sub">Français &amp; Anglais natifs</div>
        </div>
        <div class="kpi-card kpi-accent-3">
            <div class="kpi-label">Fiabilité &amp; Ancrage</div>
            <div class="kpi-value">0 % Invention</div>
            <div class="kpi-sub">Abstention si source absente</div>
        </div>
        <div class="kpi-card kpi-accent-4">
            <div class="kpi-label">Seuil de Pertinence</div>
            <div class="kpi-value">{int(settings.min_score * 100)} % min.</div>
            <div class="kpi-sub">Filtrage strict par juridiction</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div style="font-size:1.25rem;font-weight:800;">⚖️ AgentX Legal</div>
            <div style="font-size:0.82rem;opacity:0.85;margin-top:0.2rem;">
                Suite d'audit et de rédaction contractuelle
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="sidebar-stat">
            <div style="font-size:0.75rem;opacity:0.75;text-transform:uppercase;">Base active</div>
            <div style="font-size:1.35rem;font-weight:800;">{nb_chunks:,} extraits</div>
            <div style="font-size:0.8rem;opacity:0.85;">Dahir des Obligations et Contrats</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "**Engagements de conformité :**\n"
        "- Sources officielles vérifiables\n"
        "- Respect strict de la juridiction\n"
        "- Transparence des limites\n"
        "- Aide à la décision (non substitutif à un avocat)"
    )

tab_analyse, tab_search, tab_json, tab_eval = st.tabs(
    [
        "✨ Analyse & Reformulation",
        "🔎 Explorer le D.O.C.",
        "📥 Importer un Contrat (JSON)",
        "📊 Performance & Qualité",
    ]
)

with tab_analyse:
    with st.container(border=True):
        preset_name = st.selectbox(
            "Modèle de clause à analyser", list(PRESETS.keys())
        )
        preset = PRESETS[preset_name]

        col_left, col_right = st.columns(2)
        with col_left:
            title = st.text_input("Titre de la clause", value=preset["title"])
            clause_type = st.text_input(
                "Catégorie juridique", value=preset["clause_type"]
            )
            risk_label = st.selectbox(
                "Niveau de risque",
                list(RISK_LABELS.keys()),
                index=list(RISK_LABELS.keys()).index(RISK_BY_CODE[preset["risk_level"]]),
            )
        with col_right:
            jurisdiction_label = st.selectbox(
                "Droit applicable (Juridiction)",
                list(JURISDICTION_LABELS.keys()),
                index=list(JURISDICTION_LABELS.keys()).index(
                    JURISDICTION_BY_CODE[preset["jurisdiction"]]
                ),
            )
            language_label = st.selectbox(
                "Langue du document",
                list(LANGUAGE_LABELS.keys()),
                index=list(LANGUAGE_LABELS.keys()).index(
                    LANGUAGE_BY_CODE[preset["language"]]
                ),
            )
            reason = st.text_input("Motif de vigilance", value=preset["reason"])

        clause_text = st.text_area(
            "Texte intégral de la clause", value=preset["text"], height=115
        )
        run_btn = st.button("✨ Analyser et proposer une reformulation", type="primary")

    if run_btn:
        payload = {
            **preset,
            "title": title,
            "clause_type": clause_type,
            "risk_level": RISK_LABELS[risk_label],
            "jurisdiction": JURISDICTION_LABELS[jurisdiction_label],
            "language": LANGUAGE_LABELS[language_label],
            "reason": reason,
            "text": clause_text,
        }
        with st.spinner("Consultation de la base juridique et rédaction en cours..."):
            result = analyser_clause(payload)

        if result["status"] == "ok":
            st.markdown(
                '<div class="status-ok">✓ Analyse complète — Fondée sur les articles officiels retrouvés</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-warn">⚠ Sources insuffisantes — Le système s\'abstient pour garantir la fiabilité</div>',
                unsafe_allow_html=True,
            )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f'<div class="clause-card card-original">'
                f'<div class="card-label">🔴 Clause initiale</div>'
                f'<div>{html.escape(clause_text)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with c2:
            revision_text = (
                result["suggested_revision"]
                or "Aucune reformulation générée : aucune source compatible n'est disponible pour cette juridiction."
            )
            st.markdown(
                f'<div class="clause-card card-revision">'
                f'<div class="card-label">🟢 Reformulation recommandée</div>'
                f'<div>{html.escape(revision_text)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        if result["explanation"]:
            st.markdown(
                f'<div class="clause-card card-explanation">'
                f'<div class="card-label">📘 Analyse juridique</div>'
                f'<div>{html.escape(result["explanation"])}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        if result["changes_explanation"]:
            st.markdown(
                f'<div class="clause-card">'
                f'<div class="card-label">🛠️ Synthèse des améliorations</div>'
                f'<div>{html.escape(result["changes_explanation"])}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        if result["retrieved_sources"]:
            st.markdown("#### 📖 Références juridiques citées")
            for src in result["retrieved_sources"]:
                pct = min(100, max(0, round(src["score"] * 100, 1)))
                type_fr = SOURCE_TYPE_LABELS.get(src["source_type"], src["source_type"])
                st.markdown(
                    f'<div class="source-card">'
                    f'<strong>{html.escape(src["location"])}</strong> — {html.escape(src["title"])} '
                    f'&nbsp;•&nbsp; <span style="color:#4F46E5;font-weight:800;">Pertinence {pct} %</span> '
                    f'&nbsp;•&nbsp; <span style="color:#059669;font-weight:700;">{html.escape(type_fr)}</span>'
                    f'<div class="score-bar-bg"><div class="score-bar-fill" style="width:{pct}%;"></div></div>'
                    f'<div style="color:#334155;font-size:0.93rem;">{html.escape(src["passage"])}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        if result["limitations"]:
            with st.container(border=True):
                st.markdown("**⚠️ Limites et points d'attention**")
                for lim in result["limitations"]:
                    st.write(f"- {lim}")

        col_dl, col_disc = st.columns([1, 3])
        with col_dl:
            st.download_button(
                "⬇️ Exporter le rapport JSON",
                data=json.dumps(result, indent=2, ensure_ascii=False),
                file_name=f"rapport_{payload['clause_id']}.json",
                mime="application/json",
            )
        with col_disc:
            st.caption(f"⚖️ {result['disclaimer']}")

with tab_search:
    with st.container(border=True):
        st.markdown("#### 🔎 Recherche directe dans le Dahir des Obligations et Contrats")
        query_doc = st.text_input(
            "Rechercher un principe, une notion ou un article",
            value="résiliation contrat mise en demeure",
        )
        top_n = st.slider("Nombre d'articles à afficher", min_value=1, max_value=8, value=4)
        if st.button("Rechercher dans la base", type="primary"):
            with st.spinner("Recherche sémantique en cours..."):
                hits = LegalRetriever(top_k=top_n).retrieve(query_doc)
            if not hits:
                st.warning("Aucun article ne dépasse le seuil de pertinence pour cette requête.")
            else:
                for src in hits:
                    pct = min(100, max(0, round(src.score * 100, 1)))
                    st.markdown(
                        f'<div class="source-card">'
                        f'<strong>{html.escape(src.location)}</strong> '
                        f'&nbsp;•&nbsp; <span style="color:#4F46E5;font-weight:800;">{pct} % de correspondance</span>'
                        f'<div class="score-bar-bg"><div class="score-bar-fill" style="width:{pct}%;"></div></div>'
                        f'<div style="color:#334155;font-size:0.93rem;">{html.escape(src.passage)}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

with tab_json:
    with st.container(border=True):
        st.markdown("#### 📥 Analyse par fichier JSON structuré")
        uploaded = st.file_uploader("Charger un fichier .json", type=["json"])
        default_json = json.dumps(
            PRESETS["Contrat de bail — Résiliation immédiate sans préavis"],
            indent=2,
            ensure_ascii=False,
        )
        if uploaded is not None:
            default_json = uploaded.read().decode("utf-8")

        raw_json = st.text_area("Contenu JSON de la clause", value=default_json, height=230)
        if st.button("Lancer l'analyse du JSON", type="primary"):
            try:
                data = json.loads(raw_json)
                with st.spinner("Analyse en cours..."):
                    out = analyser_clause(data)
                st.json(out)
            except Exception as exc:
                st.error(f"Format JSON invalide : {exc}")

with tab_eval:
    with st.container(border=True):
        st.markdown("#### 📊 Indicateurs de fiabilité du moteur RAG")
        st.write(
            "Vérifie automatiquement le rappel des articles pertinents et le taux de refus "
            "sur les sujets hors périmètre."
        )
        if st.button("Exécuter le contrôle qualité", type="primary"):
            with st.spinner("Calcul des métriques en cours..."):
                report = evaluate_retrieval(
                    DEFAULT_BENCHMARK_CASES, LegalResearchAgent()
                )
            m1, m2, m3 = st.columns(3)
            m1.metric("Rappel (Recall@3)", f"{report.recall_at_k * 100:.0f} %")
            m2.metric(
                "Abstention hors-sujet", f"{report.abstention_accuracy * 100:.0f} %"
            )
            m3.metric("Score global", f"{report.overall_accuracy * 100:.0f} %")
            st.dataframe(
                [r.__dict__ for r in report.results], use_container_width=True
            )