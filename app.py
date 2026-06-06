import streamlit as st
import pandas as pd
import numpy as np
import re
import html
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# =========================================================
# AI Research Paper Search Engine using Hybrid Search
# Method: BM25 + Dense Semantic Retrieval
# =========================================================

st.set_page_config(
    page_title="AI Research Paper Search Engine",
    page_icon="📚",
    layout="wide"
)

# =========================================================
# CSS DESIGN
# =========================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 45%, #0f766e 100%);
    background-attachment: fixed;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

section[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid rgba(255,255,255,0.12);
}

section[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

.sidebar-title {
    font-size: 24px;
    font-weight: 800;
    margin-bottom: 25px;
    line-height: 1.4;
}

.sidebar-card {
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.15);
    padding: 16px;
    border-radius: 18px;
    margin-bottom: 18px;
    font-weight: 700;
}

.hero-box {
    background: rgba(255,255,255,0.11);
    border: 1px solid rgba(255,255,255,0.20);
    border-radius: 30px;
    padding: 45px 40px;
    margin-bottom: 35px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.30);
    backdrop-filter: blur(18px);
    text-align: center;
    animation: fadeUp 0.9s ease-in-out;
}

.hero-icon {
    font-size: 58px;
    margin-bottom: 10px;
    animation: floatIcon 3s ease-in-out infinite;
}

.main-title {
    font-size: 54px;
    font-weight: 900;
    background: linear-gradient(90deg, #67e8f9, #a7f3d0, #fef3c7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 12px;
    letter-spacing: -1px;
}

.sub-title {
    font-size: 20px;
    color: #d1d5db;
    margin-bottom: 22px;
}

.badge-row {
    display: flex;
    justify-content: center;
    gap: 12px;
    flex-wrap: wrap;
}

.tech-badge {
    padding: 9px 16px;
    border-radius: 999px;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.22);
    color: #f8fafc;
    font-weight: 700;
    font-size: 14px;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.13);
    border: 1px solid rgba(255,255,255,0.18);
    padding: 18px;
    border-radius: 20px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.18);
    backdrop-filter: blur(15px);
}

div[data-testid="stMetric"] label {
    color: #d1d5db !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

.search-box {
    background: rgba(255,255,255,0.11);
    border: 1px solid rgba(255,255,255,0.20);
    border-radius: 24px;
    padding: 28px;
    margin-top: 28px;
    margin-bottom: 18px;
    backdrop-filter: blur(16px);
    box-shadow: 0 12px 35px rgba(0,0,0,0.20);
}

.search-label {
    color: #f8fafc;
    font-size: 24px;
    font-weight: 850;
    margin-bottom: 8px;
}

.search-hint {
    color: #cbd5e1;
    font-size: 15px;
}

div[data-baseweb="input"] {
    border-radius: 18px;
    border: 1px solid rgba(103,232,249,0.6);
    background: rgba(255,255,255,0.98);
    transition: all 0.3s ease;
}

div[data-baseweb="input"]:focus-within {
    border: 1px solid #67e8f9;
    box-shadow: 0 0 25px rgba(103,232,249,0.45);
}

.result-heading {
    color: #f8fafc;
    font-size: 38px;
    font-weight: 900;
    margin: 35px 0 25px 0;
}

.paper-card {
    background: #ffffff;
    padding: 30px;
    border-radius: 26px;
    border: 1px solid rgba(255,255,255,0.55);
    margin-bottom: 25px;
    box-shadow: 0px 18px 50px rgba(0,0,0,0.24);
    transition: all 0.35s ease;
    animation: fadeUp 0.8s ease-in-out;
    position: relative;
    overflow: hidden;
}

.paper-card:hover {
    transform: translateY(-8px) scale(1.01);
    box-shadow: 0px 25px 70px rgba(0,0,0,0.36);
}

.paper-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    height: 7px;
    width: 100%;
    background: linear-gradient(90deg, #06b6d4, #10b981, #f59e0b);
}

.paper-title {
    font-size: 27px;
    font-weight: 900;
    color: #0f3f68;
    margin-bottom: 14px;
    line-height: 1.35;
}

.paper-meta {
    color: #334155;
    font-size: 15.5px;
    line-height: 1.7;
    margin-bottom: 8px;
}

.category-pill {
    display: inline-block;
    background: #e0f2fe;
    color: #075985;
    padding: 8px 13px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 800;
    margin: 8px 0 12px 0;
}

.abstract-text {
    color: #1f2937;
    font-size: 16px;
    line-height: 1.8;
    margin-top: 12px;
}

.pdf-link {
    display: inline-block;
    margin-top: 12px;
    padding: 10px 15px;
    background: #0f766e;
    color: white !important;
    border-radius: 999px;
    text-decoration: none;
    font-size: 14px;
    font-weight: 800;
}

.score-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-top: 22px;
}

.score-card {
    padding: 17px;
    border-radius: 18px;
    text-align: center;
    color: white;
}

.score-card h4 {
    margin: 0;
    font-size: 14px;
    opacity: 0.95;
}

.score-card p {
    margin: 8px 0 0 0;
    font-size: 25px;
    font-weight: 900;
}

.hybrid-score {
    background: linear-gradient(135deg, #0ea5e9, #0369a1);
}

.bm25-score {
    background: linear-gradient(135deg, #10b981, #047857);
}

.dense-score {
    background: linear-gradient(135deg, #f59e0b, #b45309);
}

.info-box {
    background: rgba(255,255,255,0.13);
    color: #f8fafc;
    border-radius: 20px;
    padding: 24px;
    border: 1px solid rgba(255,255,255,0.20);
    margin-top: 25px;
    font-size: 17px;
    line-height: 1.8;
}

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(24px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes floatIcon {
    0% {
        transform: translateY(0px);
    }
    50% {
        transform: translateY(-12px);
    }
    100% {
        transform: translateY(0px);
    }
}

@media screen and (max-width: 768px) {
    .main-title {
        font-size: 36px;
    }

    .score-grid {
        grid-template-columns: 1fr;
    }

    .hero-box {
        padding: 30px 20px;
    }
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_text(value):
    return html.escape(str(value))


# =========================================================
# LOAD DATASET
# =========================================================

@st.cache_data
def load_data():
    df = pd.read_csv("ai_papers.csv")
    df = df.fillna("")

    optional_cols = ["published", "updated", "doi", "url", "entry_id", "journal_r", "comment"]

    for col in optional_cols:
        if col not in df.columns:
            df[col] = ""

    df["search_text"] = (
        df["title"].astype(str) + " " +
        df["abstract"].astype(str) + " " +
        df["authors"].astype(str) + " " +
        df["categories"].astype(str)
    )

    df["clean_text"] = df["search_text"].apply(clean_text)

    return df


df = load_data()

# =========================================================
# BM25 MODEL
# =========================================================

@st.cache_resource
def create_bm25_model(clean_texts):
    tokenized_corpus = [text.split() for text in clean_texts]
    bm25_model = BM25Okapi(tokenized_corpus)
    return bm25_model


bm25 = create_bm25_model(df["clean_text"].tolist())

# =========================================================
# SENTENCE TRANSFORMER MODEL
# =========================================================

@st.cache_resource
def load_embedding_model():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model


model = load_embedding_model()


@st.cache_resource
def create_embeddings(texts):
    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True
    )
    return embeddings


with st.spinner("Loading AI model and creating embeddings..."):
    paper_embeddings = create_embeddings(df["clean_text"].tolist())

# =========================================================
# HYBRID SEARCH
# =========================================================

def hybrid_search(query, top_n=5, bm25_weight=0.5):
    dense_weight = 1.0 - bm25_weight

    cleaned_query = clean_text(query)
    tokenized_query = cleaned_query.split()

    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_scores = np.array(bm25_scores).reshape(-1, 1)

    if bm25_scores.max() == bm25_scores.min():
        bm25_scores_norm = np.zeros(len(bm25_scores))
    else:
        bm25_scores_norm = MinMaxScaler().fit_transform(bm25_scores).flatten()

    query_embedding = model.encode([cleaned_query], convert_to_numpy=True)
    dense_scores = cosine_similarity(query_embedding, paper_embeddings)[0]
    dense_scores = np.array(dense_scores).reshape(-1, 1)

    if dense_scores.max() == dense_scores.min():
        dense_scores_norm = np.zeros(len(dense_scores))
    else:
        dense_scores_norm = MinMaxScaler().fit_transform(dense_scores).flatten()

    final_scores = (
        bm25_weight * bm25_scores_norm +
        dense_weight * dense_scores_norm
    )

    results = df.copy()
    results["bm25_score"] = bm25_scores_norm
    results["dense_score"] = dense_scores_norm
    results["hybrid_score"] = final_scores

    results = results.sort_values(by="hybrid_score", ascending=False)

    return results.head(top_n)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown(
    '<div class="sidebar-title">⚙️ Search Control Panel</div>',
    unsafe_allow_html=True
)

top_n = st.sidebar.slider(
    "Number of results",
    min_value=3,
    max_value=20,
    value=5
)

bm25_weight = st.sidebar.slider(
    "BM25 Keyword Weight",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)

dense_weight = 1.0 - bm25_weight

st.sidebar.write("Dense Semantic Weight:", round(dense_weight, 2))

st.sidebar.markdown("---")

st.sidebar.markdown(
    '<div class="sidebar-card">📊 Dataset Info</div>',
    unsafe_allow_html=True
)

st.sidebar.write("Total Papers:", len(df))
st.sidebar.write("Columns:")
st.sidebar.write("title, abstract, authors, categories")

st.sidebar.markdown("---")

st.sidebar.markdown(
    '<div class="sidebar-card">🔍 Example Queries</div>',
    unsafe_allow_html=True
)

st.sidebar.write("genetic algorithm for scheduling")
st.sidebar.write("deep learning for medical images")
st.sidebar.write("natural language processing")
st.sidebar.write("computer vision object detection")
st.sidebar.write("machine learning classification")

# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="hero-box">
    <div class="hero-icon">📚🔎</div>
    <div class="main-title">AI Research Paper Search Engine</div>
    <div class="sub-title">
        Discover AI research papers using Hybrid Search: keyword matching + semantic meaning.
    </div>
    <div class="badge-row">
        <span class="tech-badge">BM25 Retrieval</span>
        <span class="tech-badge">Dense Search</span>
        <span class="tech-badge">Sentence Transformers</span>
        <span class="tech-badge">Streamlit UI</span>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# METRICS
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Dataset Papers", f"{len(df)}+")

with col2:
    st.metric("Search Method", "Hybrid")

with col3:
    st.metric("Ranking Scores", "3 Types")

# =========================================================
# SEARCH INPUT
# =========================================================

st.markdown("""
<div class="search-box">
    <div class="search-label">🔍 Search AI Research Papers</div>
    <div class="search-hint">
        Enter a topic, keyword, or natural language query to find relevant research papers.
    </div>
</div>
""", unsafe_allow_html=True)

query = st.text_input(
    label="Search",
    placeholder="Try: deep learning for medical images, genetic algorithm scheduling, NLP question answering...",
    label_visibility="collapsed"
)

# =========================================================
# RESULTS
# =========================================================

if query:
    with st.spinner("Searching papers using Hybrid Search..."):
        results = hybrid_search(
            query=query,
            top_n=top_n,
            bm25_weight=bm25_weight
        )

    st.markdown(
        '<div class="result-heading">🔎 Search Results</div>',
        unsafe_allow_html=True
    )

    for index, row in results.iterrows():
        title = safe_text(row["title"])
        authors = safe_text(row["authors"])
        categories = safe_text(row["categories"])
        abstract = safe_text(row["abstract"])
        url = str(row["url"]).strip()

        if len(abstract) > 750:
            short_abstract = abstract[:750] + "..."
        else:
            short_abstract = abstract

        pdf_button = ""
        if url != "":
            safe_url = html.escape(url, quote=True)
            pdf_button = f'<a href="{safe_url}" target="_blank" class="pdf-link">📄 Open Paper PDF</a>'

        card_html = f"""
<div class="paper-card">
    <div class="paper-title">📄 {title}</div>
    <p class="paper-meta"><b>👥 Authors:</b> {authors}</p>
    <span class="category-pill">🏷️ {categories}</span>
    <p class="abstract-text"><b>Abstract:</b> {short_abstract}</p>
    {pdf_button}
    <div class="score-grid">
        <div class="score-card hybrid-score">
            <h4>Hybrid Score</h4>
            <p>{row["hybrid_score"]:.4f}</p>
        </div>
        <div class="score-card bm25-score">
            <h4>BM25 Score</h4>
            <p>{row["bm25_score"]:.4f}</p>
        </div>
        <div class="score-card dense-score">
            <h4>Dense Score</h4>
            <p>{row["dense_score"]:.4f}</p>
        </div>
    </div>
</div>
"""
        st.markdown(card_html, unsafe_allow_html=True)

else:
    st.markdown("""
<div class="info-box">
    💡 Start by typing a research topic above. Example:
    <b>genetic algorithm for scheduling</b>,
    <b>deep learning for medical images</b>, or
    <b>natural language processing</b>.
</div>
""", unsafe_allow_html=True)