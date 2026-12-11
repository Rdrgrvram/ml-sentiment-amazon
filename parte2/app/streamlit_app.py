from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parte2.src.common import load_config, resolve
from parte2.src.data import strip_star_title
from parte2.src.monitoring import load_events, log_event, summarize_events
from src.preprocess import limpiar

CFG = load_config()
LABELS = ("negativo", "neutro", "positivo")
TONE = {"negativo": "#9c3d32", "neutro": "#9a7040", "positivo": "#1f6a45"}
TONE_SOFT = {"negativo": "#f8ebe8", "neutro": "#f8f1e4", "positivo": "#e7f3ec"}


def _prepare_text(text: str) -> str:
    if CFG["data"].get("strip_star_titles", True):
        return strip_star_title(text)
    return text.strip()


def _load_ec2_logreg_f1() -> float:
    comp_path = ROOT / "reports" / "comparativa_final.csv"
    if comp_path.exists():
        df = pd.read_csv(comp_path)
        chosen = df[df["elegido_por_validacion"].astype(str).str.lower() == "true"]
        if not chosen.empty and "f1_macro" in chosen:
            return float(chosen.iloc[0]["f1_macro"])
    return 0.7482716644585087


@st.cache_resource
def load_classical():
    return joblib.load(ROOT / "models" / "sentiment_logreg.joblib")


@st.cache_resource
def load_transformer():
    from transformers import pipeline

    model_dir = resolve(CFG["transformer"]["output_dir"])
    if not (model_dir / "config.json").exists():
        return None
    device: int | str = -1
    try:
        import torch

        if torch.cuda.is_available():
            device = 0
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
    except ImportError:
        device = -1
    return pipeline("text-classification", model=str(model_dir), tokenizer=str(model_dir), top_k=None, device=device)


@st.cache_resource
def load_searcher():
    from parte2.src.search import SemanticSearch

    return SemanticSearch()


def classify_classical(text: str) -> tuple[str, dict[str, float], float]:
    started = time.perf_counter()
    model = load_classical()
    cleaned = limpiar(_prepare_text(text))
    probabilities = model.predict_proba([cleaned])[0]
    scores = {str(label): float(value) for label, value in zip(model.classes_, probabilities)}
    pred = max(scores, key=scores.get)
    return pred, scores, (time.perf_counter() - started) * 1000


def classify_transformer(text: str):
    model = load_transformer()
    if model is None:
        return None
    started = time.perf_counter()
    prepared = _prepare_text(text)
    raw = model(prepared, truncation=True, max_length=CFG["transformer"]["max_length"])[0]
    scores = {str(item["label"]): float(item["score"]) for item in raw}
    pred = max(scores, key=scores.get)
    return pred, scores, (time.perf_counter() - started) * 1000


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _bars(scores: dict[str, float]) -> str:
    ordered = [label for label in LABELS if label in scores]
    ordered += [label for label in scores if label not in ordered]
    rows = []
    for label in ordered:
        value = float(scores[label])
        width = max(0.0, min(value, 1.0)) * 100
        rows.append(
            "<div class='bar-row'>"
            f"<span>{_esc(label)}</span>"
            "<div class='bar-track'><div class='bar-fill' "
            f"style='width:{width:.1f}%;background:{TONE.get(label, '#1c1915')}'></div></div>"
            f"<strong>{value:.0%}</strong>"
            "</div>"
        )
    return "".join(rows)


def _result_card(title: str, pred: str, scores: dict[str, float], latency: float) -> str:
    tone = TONE.get(pred, "#1c1915")
    soft = TONE_SOFT.get(pred, "#f7f3ec")
    return (
        "<article class='result-card'>"
        f"<p class='card-kicker'>{_esc(title)}</p>"
        f"<div class='pill' style='color:{tone};background:{soft}'>{_esc(pred)}</div>"
        f"<p class='confidence'>{scores[pred]:.0%} <span>de confianza</span></p>"
        f"{_bars(scores)}"
        f"<p class='latency'>{latency:.0f} ms</p>"
        "</article>"
    )


def _review_card(row: pd.Series) -> str:
    label = str(row["label"])
    tone = TONE.get(label, "#1c1915")
    review = "<br>".join(_esc(line) for line in str(row["review"]).splitlines())
    return (
        "<article class='review-card'>"
        "<div class='review-top'>"
        f"<span class='rank'>{int(row['rank']):02d}</span>"
        f"<span class='pill small' style='color:{tone};background:{TONE_SOFT.get(label, '#f7f3ec')}'>{_esc(label)}</span>"
        f"<span class='meta'>{int(row['rating'])} / 5</span>"
        f"<span class='meta sim'>similitud {float(row['similarity']):.3f}</span>"
        "</div>"
        f"<p class='review-body'>{review}</p>"
        "</article>"
    )


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,520;0,9..144,640;1,9..144,520&family=Outfit:wght@380;460;560&display=swap');
        :root {
          --paper: #f3eee6;
          --ink: #1c1915;
          --muted: #6f675f;
          --line: #e4d9cb;
          --card: #fffdf9;
        }
        html, body, [class*="css"] { font-family: Outfit, "Avenir Next", sans-serif; }
        .stApp {
          background:
            radial-gradient(900px 420px at 8% -10%, rgba(156, 61, 50, 0.08), transparent 60%),
            radial-gradient(800px 380px at 100% 0%, rgba(31, 106, 69, 0.08), transparent 55%),
            var(--paper);
          color: var(--ink);
        }
        .block-container { max-width: 1080px; padding-top: 1.6rem; padding-bottom: 4rem; }
        #MainMenu, footer, [data-testid="stToolbar"] { display: none; }
        header[data-testid="stHeader"] { background: transparent; }
        h1, h2, h3, .hero h1 { font-family: Fraunces, Palatino, serif; letter-spacing: -0.03em; color: var(--ink); }
        .hero { margin: 0.2rem 0 1.4rem; }
        .kicker {
          margin: 0 0 0.35rem;
          color: var(--muted);
          font-size: 0.78rem;
          letter-spacing: 0.16em;
          text-transform: uppercase;
        }
        .hero h1 {
          margin: 0;
          font-size: clamp(2.6rem, 6vw, 4.4rem);
          font-weight: 520;
          line-height: 0.95;
        }
        .hero h1 em { font-style: italic; font-weight: 520; }
        .lede { margin: 0.8rem 0 0; max-width: 38rem; color: var(--muted); font-size: 1.05rem; line-height: 1.5; }
        .stat-row { display: flex; flex-wrap: wrap; gap: 0.7rem; margin-top: 1.15rem; }
        .stat {
          background: var(--card);
          border: 1px solid var(--line);
          border-radius: 18px;
          padding: 0.75rem 0.95rem 0.7rem;
          min-width: 9.2rem;
        }
        .stat b { display: block; font-family: Fraunces, Palatino, serif; font-size: 1.45rem; font-weight: 560; }
        .stat span { color: var(--muted); font-size: 0.82rem; }
        .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; background: transparent; border-bottom: none; }
        .stTabs [data-baseweb="tab"] {
          height: auto;
          padding: 0.45rem 0.9rem;
          border-radius: 999px;
          background: transparent;
          border: 1px solid transparent;
          color: var(--muted);
        }
        .stTabs [aria-selected="true"] {
          background: var(--ink) !important;
          color: #f7f3ec !important;
        }
        .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stTextInput"] input {
          background: var(--card);
          border: 1px solid var(--line);
          border-radius: 16px;
          color: var(--ink);
          font-family: Outfit, sans-serif;
        }
        div.stButton > button {
          border: none;
          border-radius: 999px;
          background: #1c1915;
          color: #f6f1e8;
          padding: 0.55rem 1.15rem;
          font-family: Outfit, sans-serif;
          font-weight: 560;
        }
        div.stButton > button:hover { background: #3a332c; color: #f6f1e8; }
        .result-card, .review-card, .note {
          background: var(--card);
          border: 1px solid var(--line);
          border-radius: 22px;
          padding: 1.1rem 1.15rem 1rem;
        }
        .card-kicker, .note p { margin: 0; color: var(--muted); font-size: 0.82rem; letter-spacing: 0.04em; }
        .pill {
          display: inline-block;
          margin-top: 0.7rem;
          padding: 0.28rem 0.7rem;
          border-radius: 999px;
          font-weight: 560;
          text-transform: lowercase;
        }
        .pill.small { margin: 0; font-size: 0.86rem; }
        .confidence { margin: 0.65rem 0 0.8rem; font-family: Fraunces, Palatino, serif; font-size: 2rem; line-height: 1; }
        .confidence span { font-family: Outfit, sans-serif; font-size: 0.9rem; color: var(--muted); }
        .bar-row { display: grid; grid-template-columns: 5.2rem 1fr 2.6rem; gap: 0.55rem; align-items: center; margin: 0.35rem 0; font-size: 0.86rem; }
        .bar-track { height: 7px; background: #efe7dc; border-radius: 999px; overflow: hidden; }
        .bar-fill { height: 100%; border-radius: 999px; }
        .latency { margin: 0.8rem 0 0; color: var(--muted); font-size: 0.82rem; }
        .review-card { margin-bottom: 0.75rem; }
        .review-top { display: flex; flex-wrap: wrap; gap: 0.55rem 0.8rem; align-items: center; }
        .rank { font-family: Fraunces, Palatino, serif; font-size: 1.35rem; }
        .meta { color: var(--muted); font-size: 0.86rem; }
        .meta.sim { margin-left: auto; }
        .review-body { margin: 0.75rem 0 0; line-height: 1.55; font-size: 1rem; }
        .section-title { margin: 0.2rem 0 0.8rem; font-size: 1.7rem; }
        .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; }
        @media (max-width: 800px) {
          .grid-2 { grid-template-columns: 1fr; }
          .meta.sim { margin-left: 0; }
        }
        [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 16px; overflow: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero() -> None:
    transformer = _read_json(ROOT / "parte2" / "reports" / "transformer_metrics.json")
    retrieval = _read_json(resolve(CFG["evaluation"]["retrieval_metrics_path"]))
    f1 = float(transformer["test"]["f1_macro"]) if transformer else None
    ndcg = None
    if retrieval and "summary" in retrieval:
        summary = retrieval["summary"]
        for key in summary:
            if "minilm" in str(key).lower() or "faiss" in str(key).lower():
                ndcg = summary[key].get("ndcg_at_k")
                break
    stats = [
        ("49.998", "reseñas indexadas"),
        (_num(_load_ec2_logreg_f1()), "F1 test, LogReg"),
    ]
    if f1 is not None:
        stats.append((_num(f1), "F1 test, DistilBERT"))
    if isinstance(ndcg, (int, float)):
        stats.append((_num(float(ndcg)), "nDCG@5, MiniLM"))
    chips = "".join(f"<div class='stat'><b>{_esc(value)}</b><span>{_esc(label)}</span></div>" for value, label in stats)
    st.markdown(
        "<header class='hero'>"
        "<p class='kicker'>Parte II · electrónica de Amazon</p>"
        "<h1>El tono de<br>una reseña.</h1>"
        "<p class='lede'>Clasifica el sentimiento, busca reseñas parecidas por significado "
        "y mira cómo se comparan el modelo clásico y DistilBERT.</p>"
        f"<div class='stat-row'>{chips}</div>"
        "</header>",
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="Sentimiento en reseñas", page_icon="◆", layout="wide")
inject_theme()
hero()

tab_classify, tab_search, tab_compare, tab_monitor = st.tabs(
    ["Clasificar", "Búsqueda", "Comparación", "Monitoreo"]
)

with tab_classify:
    st.markdown("<h2 class='section-title'>Clasificar una reseña</h2>", unsafe_allow_html=True)
    text = st.text_area(
        "Reseña en inglés",
        "The battery died after two days and it is not worth the money.",
        height=140,
        label_visibility="collapsed",
        placeholder="Pega una reseña en inglés",
    )
    use_transformer = st.checkbox("Comparar con DistilBERT", value=True)
    if st.button("Clasificar", type="primary") and text.strip():
        pred, scores, latency = classify_classical(text)
        st.session_state["clf"] = {
            "text": text,
            "pred": pred,
            "scores": scores,
            "latency": latency,
            "use_transformer": use_transformer,
            "transformer": None,
            "transformer_error": None,
            "missing_model": False,
        }
        log_event(
            "classification",
            {"model": "logreg", "prediction": pred, "confidence": scores[pred], "latency_ms": latency, "text_length": len(text)},
        )
        if use_transformer:
            try:
                result = classify_transformer(text)
            except Exception as exc:
                result = None
                st.session_state["clf"]["transformer_error"] = str(exc)
            if result:
                t_pred, t_scores, t_latency = result
                st.session_state["clf"]["transformer"] = {"pred": t_pred, "scores": t_scores, "latency": t_latency}
                log_event(
                    "classification",
                    {
                        "model": "distilbert",
                        "prediction": t_pred,
                        "confidence": t_scores[t_pred],
                        "latency_ms": t_latency,
                        "text_length": len(text),
                    },
                )
            elif not (resolve(CFG["transformer"]["output_dir"]) / "config.json").exists():
                st.session_state["clf"]["missing_model"] = True

    saved = st.session_state.get("clf")
    if saved:
        cards = [_result_card("Regresión logística", saved["pred"], saved["scores"], saved["latency"])]
        transformer = saved.get("transformer")
        if transformer:
            cards.append(_result_card("DistilBERT", transformer["pred"], transformer["scores"], transformer["latency"]))
        st.markdown(f"<div class='grid-2'>{''.join(cards)}</div>", unsafe_allow_html=True)
        if saved.get("transformer_error"):
            st.warning(f"DistilBERT no está disponible: {saved['transformer_error']}")
        elif saved.get("missing_model"):
            st.info("Entrena DistilBERT con `python -m parte2.src.train_transformer` para habilitar esta comparación.")

with tab_search:
    st.markdown("<h2 class='section-title'>Buscar por significado</h2>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([3, 1, 1])
    query = c1.text_input("Consulta", "does not hold a charge", label_visibility="collapsed", placeholder="Qué quieres encontrar")
    sentiment = c2.selectbox("Sentimiento", ["todos", "negativo", "neutro", "positivo"])
    k = c3.slider("Resultados", 3, 20, CFG["retrieval"]["default_k"])
    rating_range = st.slider("Estrellas", 1, 5, (1, 5))
    if st.button("Buscar", type="primary") and query.strip():
        try:
            response = load_searcher().search(
                query,
                k=k,
                sentiment=None if sentiment == "todos" else sentiment,
                min_rating=rating_range[0],
                max_rating=rating_range[1],
            )
            top_similarity = float(response.results["similarity"].max()) if not response.results.empty else 0.0
            log_event(
                "search",
                {
                    "latency_ms": response.latency_ms,
                    "top_similarity": top_similarity,
                    "result_count": len(response.results),
                    "query_length": len(query),
                    "sentiment_filter": sentiment,
                },
            )
            st.session_state["search"] = {
                "query": query,
                "latency": response.latency_ms,
                "rows": response.results.to_dict(orient="records"),
                "error": None,
            }
        except Exception as exc:
            st.session_state["search"] = {"error": str(exc), "rows": [], "query": query, "latency": None}

    found = st.session_state.get("search")
    if found and found.get("error"):
        st.error(f"El índice no está disponible: {found['error']}")
        st.code("python -m parte2.src.build_retrieval")
    elif found:
        st.markdown(
            f"<p class='lede'>{len(found['rows'])} reseñas · {found['latency']:.0f} ms · “{_esc(found['query'])}”</p>",
            unsafe_allow_html=True,
        )
        cards = "".join(_review_card(pd.Series(row)) for row in found["rows"])
        st.markdown(cards, unsafe_allow_html=True)

with tab_compare:
    st.markdown("<h2 class='section-title'>Qué quedó medido</h2>", unsafe_allow_html=True)
    st.markdown(
        "<div class='note'><p>Mismos datos y la misma partición del EC2. "
        "El test se usó una sola vez, después de elegir el modelo con validación.</p></div>",
        unsafe_allow_html=True,
    )
    transformer_metrics = resolve("parte2/reports/transformer_metrics.json")
    if transformer_metrics.exists():
        tm = _read_json(transformer_metrics) or {}
        logreg_f1 = _load_ec2_logreg_f1()
        distil_f1 = float(tm["test"]["f1_macro"])
        st.markdown(
            "<div class='stat-row' style='margin:1rem 0 1.2rem'>"
            f"<div class='stat'><b>{_num(logreg_f1)}</b><span>F1 test · LogReg</span></div>"
            f"<div class='stat'><b>{_num(distil_f1)}</b><span>F1 test · {_esc(tm['model_name'])}</span></div>"
            f"<div class='stat'><b>+{_num(distil_f1 - logreg_f1)}</b><span>mejora en test</span></div>"
            "</div>",
            unsafe_allow_html=True,
        )
    metrics_path = resolve(CFG["evaluation"]["retrieval_metrics_path"])
    if metrics_path.exists():
        metrics = _read_json(metrics_path) or {}
        st.markdown("<h3 class='section-title'>Recuperación</h3>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(metrics["summary"]).T, use_container_width=True)
    else:
        st.info("Aún no hay métricas finales de recuperación.")
        st.code("python -m parte2.src.evaluate_retrieval generate\n# completar relevance\npython -m parte2.src.evaluate_retrieval score")

with tab_monitor:
    st.markdown("<h2 class='section-title'>Monitoreo</h2>", unsafe_allow_html=True)
    events = load_events()
    summary = summarize_events(events)
    chips = [
        (str(summary.get("events", 0)), "eventos"),
        (f"{summary.get('latency_ms_mean', 0):.0f} ms", "latencia media"),
        (f"{summary.get('latency_ms_p95', 0):.0f} ms", "latencia p95"),
        (f"{summary.get('low_confidence_rate', 0):.0%}", "baja confianza"),
    ]
    st.markdown(
        "<div class='stat-row'>"
        + "".join(f"<div class='stat'><b>{_esc(value)}</b><span>{_esc(label)}</span></div>" for value, label in chips)
        + "</div>",
        unsafe_allow_html=True,
    )
    for alert in summary.get("alerts", []):
        st.warning(alert)
    if summary.get("by_model"):
        st.markdown("<h3 class='section-title'>Por modelo</h3>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(summary["by_model"]).T, use_container_width=True)
    if summary.get("prediction_counts"):
        counts = summary["prediction_counts"]
        total = sum(counts.values()) or 1
        st.markdown("<h3 class='section-title'>Predicciones</h3>", unsafe_allow_html=True)
        st.markdown(
            "<article class='result-card'>"
            + _bars({label: counts.get(label, 0) / total for label in LABELS})
            + "</article>",
            unsafe_allow_html=True,
        )
    if not events.empty:
        st.markdown("<h3 class='section-title'>Últimos eventos</h3>", unsafe_allow_html=True)
        st.dataframe(events.tail(100).iloc[::-1], use_container_width=True)
    st.markdown(
        "<p class='lede'>No se guarda el texto de la consulta. Solo clase, confianza, longitud, latencia y similitud.</p>",
        unsafe_allow_html=True,
    )
