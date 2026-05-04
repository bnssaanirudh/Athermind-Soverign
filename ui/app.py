"""
AetherMind-Sovereign :: Premium Streamlit Dashboard v2
4-page research-grade interface with live telemetry, graph visualisation,
knowledge base management, and benchmark analytics.
"""
import sys, os, time, json
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from agents.controller import RecursiveLAM
from core.inference import LlamaInference
from core.telemetry import setup_logging
from memory.vector_db import MemoryLayer

setup_logging()

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AetherMind Sovereign",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #020b18 0%, #040d1a 50%, #060f1e 100%);
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020b18, #050e1c) !important;
    border-right: 1px solid rgba(0,255,136,0.15) !important;
}

/* Glass cards */
.glass {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(0,255,136,0.15);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    backdrop-filter: blur(12px);
    transition: all 0.3s ease;
}
.glass:hover {
    border-color: rgba(0,255,136,0.4);
    transform: translateY(-2px);
    box-shadow: 0 12px 40px rgba(0,255,136,0.1);
}

/* Neon gradient text */
.neon { background: linear-gradient(90deg,#00ff88,#00b8ff,#a855f7); -webkit-background-clip:text; -webkit-text-fill-color:transparent; font-weight:800; }

/* Metric cards */
.metric-card {
    background: rgba(0,255,136,0.05);
    border: 1px solid rgba(0,255,136,0.2);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-val { font-size:2rem; font-weight:800; color:#00ff88; }
.metric-lbl { font-size:0.78rem; color:#94a3b8; text-transform:uppercase; letter-spacing:.05em; }

/* Step log */
.step-log {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    background: rgba(0,0,0,0.4);
    border: 1px solid rgba(0,255,136,0.1);
    border-radius: 10px;
    padding: 1rem;
    max-height: 360px;
    overflow-y: auto;
}

/* Tag badges */
.badge {
    display:inline-block; padding:2px 10px; border-radius:99px;
    font-size:0.72rem; font-weight:600; letter-spacing:.04em;
    background:rgba(0,255,136,0.12); color:#00ff88; border:1px solid rgba(0,255,136,0.3);
    margin:2px;
}
.badge-blue  { background:rgba(0,184,255,0.12); color:#00b8ff; border-color:rgba(0,184,255,0.3); }
.badge-purple{ background:rgba(168,85,247,0.12); color:#a855f7; border-color:rgba(168,85,247,0.3); }
.badge-red   { background:rgba(255,80,80,0.12);  color:#ff5050; border-color:rgba(255,80,80,0.3);  }

/* Button */
.stButton>button {
    background: linear-gradient(90deg,#00ff88,#00b8ff) !important;
    color:#000 !important; font-weight:700 !important;
    border:none !important; border-radius:10px !important;
    padding:.55rem 2rem !important;
    box-shadow:0 0 20px rgba(0,255,136,0.35) !important;
    transition:all .3s ease !important;
}
.stButton>button:hover { transform:scale(1.04) !important; box-shadow:0 0 30px rgba(0,255,136,0.55) !important; }

/* Text inputs */
.stTextArea textarea, .stTextInput input {
    background:rgba(255,255,255,0.04) !important;
    border:1px solid rgba(0,255,136,0.2) !important;
    border-radius:10px !important; color:#e2e8f0 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { background:transparent; gap:.5rem; }
.stTabs [data-baseweb="tab"] {
    border-radius:8px; padding:.4rem 1.2rem;
    color:#94a3b8; border:1px solid rgba(255,255,255,0.06);
}
.stTabs [aria-selected="true"] {
    background:rgba(0,255,136,0.1) !important;
    color:#00ff88 !important; border-color:rgba(0,255,136,0.3) !important;
}

/* Scrollbar */
::-webkit-scrollbar { width:5px; } 
::-webkit-scrollbar-track { background:rgba(0,0,0,0.2); }
::-webkit-scrollbar-thumb { background:rgba(0,255,136,0.3); border-radius:3px; }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<h2 class='neon'>🌌 AetherMind</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;font-size:.8rem;margin-top:-.6rem;'>Sovereign v2.0 · Research Framework</p>", unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🏠 Overview", "⚡ Execution Engine", "🧠 Knowledge Base", "📊 Analytics"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    mem = MemoryLayer()
    health = mem.health()
    status_color = "🟢" if health["status"] == "ok" else "🟡"
    st.markdown(f"**{status_color} System Status:** {'Online' if health['status']=='ok' else 'Degraded'}")
    st.markdown(f"**💾 DB Docs:** `{health['document_count']}`")
    st.markdown(f"**🤖 Encoder:** `{health['embedding_model']}`")
    st.markdown("---")
    st.markdown("<p style='color:#334155;font-size:.7rem;text-align:center;'>AMS © 2025 · IEEE/ACM Research Grade</p>", unsafe_allow_html=True)

# ─── Page 1: Overview ─────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.markdown("<h1 style='text-align:center;font-size:3.2rem;margin-bottom:.2rem;'><span class='neon'>AetherMind Sovereign</span></h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#64748b;font-size:1.1rem;margin-bottom:3rem;'>Recursive Autonomous Knowledge Synthesis · 1-Bit Quantised LLM Framework</p>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in zip(
        [c1, c2, c3, c4],
        ["1-Bit", "8 Steps", "4-Layer", "9 Actions"],
        ["LLM Architecture", "Max Recursion", "Watchdog Security", "Action Types"],
    ):
        col.markdown(f"<div class='metric-card'><div class='metric-val'>{val}</div><div class='metric-lbl'>{lbl}</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class='glass'>
        <h3 class='neon'>⚡ 1-Bit Efficiency</h3>
        <p style='color:#94a3b8;'>Runs on highly quantised BitNet/LLaMA GGUF models (&lt;8 GB RAM). Achieves complex multi-step reasoning on commodity hardware without GPU clusters.</p>
        <span class='badge'>BitNet b1.58</span> <span class='badge'>llama.cpp</span>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class='glass'>
        <h3 class='neon'>🔄 Recursive LAM Loop</h3>
        <p style='color:#94a3b8;'>Large Action Model (LAM) with 9 atomic action types: PLAN → SEARCH → READ → VERIFY → HYPOTHESIZE → RESOLVE_CONFLICT → REFLECT → SYNTHESIZE.</p>
        <span class='badge-blue badge'>Self-Reflection</span> <span class='badge-blue badge'>Hypothesis Gen</span>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class='glass'>
        <h3 class='neon'>🛡️ Sovereign Watchdog</h3>
        <p style='color:#94a3b8;'>4-layer security: Pydantic v2 schema validation → allow-list enforcement → query length bounds → rate-limit hooks. Prevents prompt-injection and hallucinated actions.</p>
        <span class='badge-purple badge'>Pydantic v2</span> <span class='badge-purple badge'>4-Layer Guard</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class='glass'>
        <h3 class='neon'>🧬 Verification Engine</h3>
        <p style='color:#94a3b8;'>Dual-strategy claim verification: stop-word-filtered lexical overlap + SentenceTransformer cosine-similarity. Citation enforcement with [SourceID] notation.</p>
        <span class='badge'>Lexical + Semantic</span>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class='glass'>
        <h3 class='neon'>📊 Knowledge Graph</h3>
        <p style='color:#94a3b8;'>NetworkX reasoning DAG with Mermaid export, critical-path detection, topological provenance chain, and Cytoscape-compatible JSON export.</p>
        <span class='badge-blue badge'>NetworkX</span> <span class='badge-blue badge'>Mermaid</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("""<div class='glass' style='margin-top:1rem;'>
    <h4 style='color:#e2e8f0;'>📖 Quick Start</h4>
    <ol style='color:#94a3b8;line-height:2;'>
    <li>Navigate to <b style='color:#00ff88;'>⚡ Execution Engine</b> and enter a research goal.</li>
    <li>Hit <b style='color:#00ff88;'>Start Reasoning</b> — watch the live agent telemetry stream.</li>
    <li>Review the Synthesis Report, Reasoning Graph, and Self-Reflection.</li>
    <li>Upload documents in <b style='color:#00ff88;'>🧠 Knowledge Base</b> to enrich future searches.</li>
    <li>Check <b style='color:#00ff88;'>📊 Analytics</b> for benchmark results and latency metrics.</li>
    </ol>
    </div>""", unsafe_allow_html=True)

# ─── Page 2: Execution Engine ─────────────────────────────────────────────────
elif page == "⚡ Execution Engine":
    st.markdown("<h2><span class='neon'>⚡ Execution Engine</span></h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;'>Initiate the recursive LAM loop to autonomously reason over your research objective.</p>", unsafe_allow_html=True)

    goal = st.text_area(
        "🎯 Research Objective",
        "Analyse the impact of 1-bit LLM quantisation on reasoning accuracy in resource-constrained environments.",
        height=100,
    )

    col_a, col_b, col_c = st.columns([1, 1, 4])
    with col_a:
        max_steps = st.number_input("Max Steps", min_value=2, max_value=12, value=8)
    with col_b:
        st.markdown("<br>", unsafe_allow_html=True)
        start = st.button("🚀 Start Reasoning")

    if start and goal.strip():
        # ── Live metrics ──
        m1, m2, m3, m4 = st.columns(4)
        step_ph  = m1.empty()
        lat_ph   = m2.empty()
        claim_ph = m3.empty()
        conf_ph  = m4.empty()

        for ph, val, lbl in [(step_ph,"0","Step"), (lat_ph,"0ms","Latency"), (claim_ph,"0","Claims"), (conf_ph,"—","Confidence")]:
            ph.markdown(f"<div class='metric-card'><div class='metric-val'>{val}</div><div class='metric-lbl'>{lbl}</div></div>", unsafe_allow_html=True)

        log_ph = st.empty()
        logs = []
        t_start = time.time()

        def on_step(info):
            icon = {"PLAN":"📋","SEARCH":"🔍","READ":"📖","VERIFY":"✅","HYPOTHESIZE":"💡",
                    "RESOLVE_CONFLICT":"⚖️","REFLECT":"🪞","SYNTHESIZE":"🧬"}.get(info["action_type"],"⚙️")
            ts = datetime.now().strftime("%H:%M:%S")
            logs.append(f"[{ts}] {icon} [{info['step']:02d}] {info['action_type']:<18} → {info['query'][:60]}")
            if info.get("rationale"):
                logs.append(f"         💭 {info['rationale'][:80]}")
            log_ph.markdown(f"<div class='step-log'>" + "<br>".join(logs[-20:]) + "</div>", unsafe_allow_html=True)
            elapsed = int((time.time()-t_start)*1000)
            step_ph.markdown(f"<div class='metric-card'><div class='metric-val'>{info['step']}/{max_steps}</div><div class='metric-lbl'>Step</div></div>", unsafe_allow_html=True)
            lat_ph.markdown(f"<div class='metric-card'><div class='metric-val'>{elapsed}ms</div><div class='metric-lbl'>Latency</div></div>", unsafe_allow_html=True)

        with st.spinner("Initialising AMS framework..."):
            llm = LlamaInference()
            agent = RecursiveLAM(llm, max_steps=max_steps, step_callback=on_step)

        with st.spinner("Running recursive reasoning loop..."):
            final = agent.run(goal)

        # Update final metrics
        elapsed_ms = int(final.elapsed_ms())
        n_claims = len(final.claims)
        confidence = final.synthesis_report.confidence_score if final.synthesis_report else 0.0
        step_ph.markdown(f"<div class='metric-card'><div class='metric-val'>{final.current_step}/{max_steps}</div><div class='metric-lbl'>Steps</div></div>", unsafe_allow_html=True)
        lat_ph.markdown(f"<div class='metric-card'><div class='metric-val'>{elapsed_ms}ms</div><div class='metric-lbl'>Latency</div></div>", unsafe_allow_html=True)
        claim_ph.markdown(f"<div class='metric-card'><div class='metric-val'>{n_claims}</div><div class='metric-lbl'>Claims</div></div>", unsafe_allow_html=True)
        conf_ph.markdown(f"<div class='metric-card'><div class='metric-val'>{confidence:.0%}</div><div class='metric-lbl'>Confidence</div></div>", unsafe_allow_html=True)

        st.success("✅ Reasoning complete!", icon="🌌")

        tabs = st.tabs(["📋 Synthesis Report", "🧠 Reasoning Graph", "🪞 Self-Reflection", "🔬 Hypotheses", "📜 Action History"])

        # Tab 1: Report
        with tabs[0]:
            if final.synthesis_report:
                r = final.synthesis_report
                st.markdown(f"### {r.title}")
                st.markdown(f"<div class='glass'>{r.summary}</div>", unsafe_allow_html=True)
                if r.key_findings:
                    st.markdown("**Key Findings**")
                    for f in r.key_findings:
                        st.markdown(f"- {f}")
                c1, c2 = st.columns(2)
                with c1:
                    st.metric("Verified Claims", len(r.verified_claims))
                    st.metric("Sources Used", len(r.sources_used))
                with c2:
                    st.metric("Disputed Claims", len(r.disputed_claims))
                    st.metric("Confidence Score", f"{r.confidence_score:.0%}")
            else:
                st.info("No synthesis report generated.")
            if final.plan_steps:
                st.markdown("**📋 Research Plan**")
                for s in final.plan_steps:
                    st.markdown(f"- {s}")

        # Tab 2: Graph
        with tabs[1]:
            graph_data = agent.executor.graph.export_graph()
            mermaid = agent.executor.graph.to_mermaid()
            stats = agent.executor.graph.stats()
            c1, c2, c3 = st.columns(3)
            c1.metric("Graph Nodes", stats["nodes"])
            c2.metric("Graph Edges", stats["edges"])
            c3.metric("Critical Path Length", stats["critical_path_length"])
            st.markdown("**Reasoning DAG (Mermaid)**")
            st.code(mermaid, language="mermaid")
            with st.expander("📦 Raw Node-Link JSON"):
                st.json(graph_data)

        # Tab 3: Reflection
        with tabs[2]:
            if final.self_reflection:
                st.markdown(f"<div class='glass'><h4>🪞 Agent Self-Critique</h4><p style='color:#94a3b8;'>{final.self_reflection}</p></div>", unsafe_allow_html=True)
            else:
                st.info("Self-reflection was not triggered during this run.")

        # Tab 4: Hypotheses
        with tabs[3]:
            if final.hypotheses:
                for i, h in enumerate(final.hypotheses, 1):
                    st.markdown(f"<div class='glass'><span class='badge-purple badge'>H{i}</span><p style='color:#e2e8f0;margin-top:.5rem;'>{h}</p></div>", unsafe_allow_html=True)
            else:
                st.info("No hypotheses generated in this run.")

        # Tab 5: History
        with tabs[4]:
            for i, action in enumerate(final.history):
                with st.expander(f"[{i+1}] {action.action_type.value} — {action.query[:60]}"):
                    st.write(f"**Query:** {action.query}")
                    if action.rationale:
                        st.write(f"**Rationale:** {action.rationale}")
                    st.write(f"**Timestamp:** {action.timestamp}")

        # Store session
        if "run_history" not in st.session_state:
            st.session_state.run_history = []
        st.session_state.run_history.append({
            "goal": goal[:60],
            "steps": final.current_step,
            "latency_ms": elapsed_ms,
            "claims": n_claims,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
        })

# ─── Page 3: Knowledge Base ───────────────────────────────────────────────────
elif page == "🧠 Knowledge Base":
    st.markdown("<h2><span class='neon'>🧠 Vector Knowledge Base</span></h2>", unsafe_allow_html=True)
    mem = MemoryLayer()
    health = mem.health()

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='metric-card'><div class='metric-val'>{health['document_count']}</div><div class='metric-lbl'>Documents Stored</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-card'><div class='metric-val'>{'🟢' if health['status']=='ok' else '🟡'}</div><div class='metric-lbl'>ChromaDB Status</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-card'><div class='metric-val'>Cosine</div><div class='metric-lbl'>Distance Metric</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["➕ Ingest Documents", "🔍 Semantic Search"])

    with tab1:
        st.markdown("#### Add Documents to Knowledge Base")
        doc_title = st.text_input("Document Title / Source ID", "research_paper_001")
        doc_text  = st.text_area("Document Content", height=200,
                                  placeholder="Paste the full text of a paper, report, or article here...")
        doc_year  = st.number_input("Publication Year", min_value=1990, max_value=2030, value=2024)
        doc_cred  = st.slider("Source Credibility (0-1)", 0.0, 1.0, 0.8, 0.05)

        if st.button("📥 Ingest Document"):
            if doc_text.strip():
                added = mem.add_documents(
                    docs=[doc_text],
                    metadatas=[{"source": doc_title, "year": int(doc_year), "credibility": doc_cred}],
                )
                if added > 0:
                    st.success(f"✅ Document '{doc_title}' ingested successfully!")
                else:
                    st.warning("⚠️ Document already exists in the knowledge base (duplicate).")
            else:
                st.error("Document content cannot be empty.")

    with tab2:
        st.markdown("#### Semantic Search")
        search_q = st.text_input("Search Query", "1-bit quantisation accuracy tradeoff")
        top_k    = st.slider("Top-K Results", 1, 10, 5)
        if st.button("🔍 Search"):
            results = mem.search(search_q, top_k=top_k)
            if results:
                for r in results:
                    with st.expander(f"[Score: {r['score']:.3f}] {r['id']}"):
                        st.write(r["document"][:500])
                        st.json(r["metadata"])
            else:
                st.info("No results found.")

# ─── Page 4: Analytics ────────────────────────────────────────────────────────
elif page == "📊 Analytics":
    st.markdown("<h2><span class='neon'>📊 Analytics & Benchmarks</span></h2>", unsafe_allow_html=True)

    history = st.session_state.get("run_history", [])

    if not history:
        st.markdown("""<div class='glass'>
        <h4>No runs yet</h4>
        <p style='color:#64748b;'>Execute at least one reasoning job in the Execution Engine, then return here to see analytics.</p>
        </div>""", unsafe_allow_html=True)

        # Show static benchmark preview
        st.markdown("#### Benchmark Preview (Illustrative)")
        bench_data = {
            "Query": ["Climate Policy Analysis", "LLM Quantisation Review", "Causal Inference Survey"],
            "Steps": [6, 7, 5],
            "Latency (ms)": [1240, 1580, 980],
            "Claims": [4, 6, 3],
            "Confidence": [0.72, 0.81, 0.68],
        }
        df = pd.DataFrame(bench_data)
        fig = px.bar(df, x="Query", y="Latency (ms)", color="Confidence",
                     color_continuous_scale=["#00ff88","#00b8ff"],
                     template="plotly_dark", title="Illustrative Benchmark Latencies")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        df = pd.DataFrame(history)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Runs", len(df))
        c2.metric("Avg Latency", f"{df['latency_ms'].mean():.0f} ms")
        c3.metric("Avg Confidence", f"{df['confidence'].mean():.0%}")

        fig1 = px.line(df, x=df.index, y="latency_ms", markers=True,
                       template="plotly_dark", title="Latency per Run (ms)",
                       color_discrete_sequence=["#00ff88"])
        fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.2)")
        st.plotly_chart(fig1, use_container_width=True)

        fig2 = px.scatter(df, x="steps", y="confidence", size="claims", color="latency_ms",
                          color_continuous_scale=["#00ff88","#00b8ff"],
                          template="plotly_dark", title="Steps vs Confidence (bubble=claims)",
                          hover_data=["goal"])
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.2)")
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Run History")
        st.dataframe(df.style.background_gradient(subset=["confidence"], cmap="Greens"), use_container_width=True)

        if st.button("🗑️ Clear History"):
            st.session_state.run_history = []
            st.rerun()
