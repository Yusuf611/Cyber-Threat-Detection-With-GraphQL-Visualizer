import os
import re
import json
from datetime import datetime

import streamlit as st
import joblib
import pandas as pd
import plotly.express as px

from scripts.url_features import extract_url_features
from scripts.xai_url import explain_url
from scripts.xai_text import top_text_tokens
from history_db import init_db, save_scan, get_all_scans, get_stats

st.set_page_config(
    page_title="Cyber Threat Detection System",
    page_icon="🛡️",
    layout="wide",
)

# ========== DARK THEME CSS ==========
st.markdown(
    """
    <style>
    .stApp { background: #0b1120; color: #e0e0e0; }
    .app-title { font-size:28px; font-weight:700; color: #ffffff; }
    .muted { color: #a0a0a0; margin-bottom:12px; }
    .result-box { padding:14px; border-radius:10px; background: #1e293b; border-left:6px solid #3b82f6; box-shadow: 0 6px 18px rgba(0,0,0,0.2); margin-top:8px; color: #e0e0e0; }
    [data-testid="stSidebar"] { background: #0f172a; color: #ffffff; }
    .stButton>button { background: #1e293b; color: white; border-radius:10px; font-weight:700; transition: all 150ms; border: 1px solid #3b82f6; }
    .stButton>button:hover { transform: translateY(-2px); background: #2d3a5e; }
    .stTextInput>div>div>input, .stTextArea>div>div>textarea { background-color: #1e293b; color: white; border: 1px solid #3b82f6; }
    .stDataFrame { background-color: #1e293b; color: white; }
    .streamlit-expanderHeader { background-color: #1e293b; color: white; }
    .stAlert { background-color: #1e293b; color: white; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Load local models ----------
base_path = os.path.dirname(os.path.abspath(__file__))
models_path = os.path.join(base_path, "models")
DB_PATH = os.path.join(base_path, "threat_history.db")

url_model = None
text_model = None
tfidf = None

try:
    url_model = joblib.load(os.path.join(models_path, "url_model.joblib"))
    text_model = joblib.load(os.path.join(models_path, "text_model.joblib"))
    tfidf = joblib.load(os.path.join(models_path, "tfidf_vectorizer.joblib"))
except Exception as e:
    st.warning(f"⚠️ Some models failed to load: {e}")

# ---------- Load malware DB for hash lookup ----------
def load_malware_db():
    db_path = os.path.join(base_path, "malware_db.json")
    if not os.path.exists(db_path):
        return {}
    with open(db_path, "r", encoding="utf-8") as f:
        return json.load(f)

malware_db = load_malware_db()

# ---------- Helper: detect input type ----------
def detect_input_type(text: str):
    text = text.strip()
    if re.fullmatch(r'[a-fA-F0-9]{64}', text):
        return "hash"
    if re.match(r'^https?://', text) or ('.' in text and not text.startswith(('http', 'https'))):
        return "url"
    return "text"

# ---------- Rule-based override for URLs ----------
def rule_based_override(url, ml_prob):
    url_lower = url.lower()
    if ('login' in url_lower or 'verify' in url_lower) and 'paypal' in url_lower:
        return 0.95
    if ('secure' in url_lower or 'update' in url_lower) and ('bank' in url_lower or 'chase' in url_lower or 'wellsfargo' in url_lower):
        return 0.90
    suspicious_tlds = ['.xyz', '.top', '.club', '.loan', '.win', '.bid']
    if any(tld in url_lower for tld in suspicious_tlds):
        if any(kw in url_lower for kw in ['login', 'verify', 'secure', 'account', 'update']):
            return 0.85
    if url.count('-') >= 3 and any(kw in url_lower for kw in ['login', 'verify', 'secure']):
        return 0.80
    return ml_prob

# ---------- Threat scanner logic ----------
def scan_hash(hash_value):
    if hash_value in malware_db:
        return {"is_malicious": True, "label": malware_db[hash_value], "confidence": 1.0}
    else:
        return {"is_malicious": False, "label": "Not in local DB", "confidence": 0.0}

def scan_url(url):
    if url_model is None:
        return None
    feats = extract_url_features(url)
    df_feat = pd.DataFrame([feats])
    prob = url_model.predict_proba(df_feat)[0][1]
    prob = rule_based_override(url, prob)
    threshold = 0.3
    return {
        "is_malicious": prob > threshold,
        "confidence": prob,
        "label": "Malicious" if prob > threshold else "Safe"
    }

def scan_text(txt):
    if text_model is None or tfidf is None:
        return None
    X = tfidf.transform([txt])
    pred = text_model.predict(X)[0]
    prob = 1.0 if pred != "Safe" else 0.0
    if hasattr(text_model, "predict_proba"):
        probs = text_model.predict_proba(X)[0]
        classes = text_model.classes_
        if "Safe" in classes:
            safe_idx = list(classes).index("Safe")
            prob = 1 - probs[safe_idx]
    return {"is_malicious": pred != "Safe", "confidence": prob, "label": pred}

# ---------- GraphQL Tree Visualizer (Option A: clean hierarchy with arrows) ----------
def unwrap_type(type_obj):
    """Return base type name after unwrapping NON_NULL and LIST."""
    if not type_obj:
        return None
    if type_obj.get('kind') in ['NON_NULL', 'LIST']:
        return unwrap_type(type_obj.get('ofType'))
    return type_obj.get('name')

def format_field_type(type_obj):
    """Return a readable string for a field type (e.g., '[Character!]!')."""
    if not type_obj:
        return "Unknown"
    kind = type_obj.get('kind')
    if kind == 'NON_NULL':
        return format_field_type(type_obj.get('ofType')) + "!"
    elif kind == 'LIST':
        return "[" + format_field_type(type_obj.get('ofType')) + "]"
    else:
        return type_obj.get('name', 'Unknown')

def build_tree_html(introspection_json):
    """
    Parse introspection JSON and generate an HTML/CSS tree view.
    Shows only OBJECT, INPUT_OBJECT, INTERFACE, UNION types.
    Fields that point to other objects show an arrow (→).
    """
    try:
        data = json.loads(introspection_json)
        if 'data' in data and '__schema' in data['data']:
            schema = data['data']['__schema']
        elif '__schema' in data:
            schema = data['__schema']
        else:
            return None, "Invalid introspection JSON: missing '__schema'"
    except json.JSONDecodeError as e:
        return None, f"Invalid JSON format: {e}"

    types = schema.get('types', [])
    
    interesting_kinds = {'OBJECT', 'INPUT_OBJECT', 'INTERFACE', 'UNION'}
    type_map = {}
    
    for t in types:
        name = t.get('name')
        kind = t.get('kind')
        if not name or name.startswith('__'):
            continue
        if kind not in interesting_kinds:
            continue
        
        fields = []
        raw_fields = t.get('fields')
        if raw_fields:  # FIX: only iterate if not None
            for field in raw_fields:
                field_name = field.get('name')
                field_type_obj = field.get('type', {})
                target_name = unwrap_type(field_type_obj)
                display_type = format_field_type(field_type_obj)
                fields.append({
                    'name': field_name,
                    'target': target_name,
                    'display_type': display_type
                })
        
        type_map[name] = {
            'kind': kind,
            'fields': fields
        }
    
    if not type_map:
        return None, "No object/interface/union types found in schema"
    
    # Identify root types (Query, Mutation, Subscription)
    roots = []
    for root_candidate in ['Query', 'Mutation', 'Subscription']:
        if root_candidate in type_map:
            roots.append(root_candidate)
    other_types = [t for t in type_map if t not in roots]
    ordered_types = roots + sorted(other_types)
    
    # Build HTML
    html_parts = [
        '<div style="font-family: monospace; font-size: 14px; line-height: 1.6; color: #e0e0e0;">'
    ]
    
    html_parts.append('''
    <div style="background: #1e293b; padding: 10px; border-radius: 8px; margin-bottom: 20px;">
        <strong>📖 Legend:</strong><br/>
        🔵 <span style="color:#3b82f6;">Blue</span> = Objects & Interfaces & Unions<br/>
        🟢 <span style="color:#22c55e;">Green</span> = Field points to another object (arrow → shows connection)<br/>
        ➡️ Arrow indicates that the field returns an object type (clickable name)<br/>
        📦 Indentation shows nesting; fields that return scalars show type (e.g., <span style="color:#f97316;">String</span>, <span style="color:#f97316;">Int</span>)
    </div>
    ''')
    
    for type_name in ordered_types:
        info = type_map[type_name]
        kind = info['kind']
        border_color = '#3b82f6' if kind in ('OBJECT', 'INTERFACE', 'UNION') else '#a855f7'
        
        html_parts.append(f'''
        <div style="background: #0f172a; border-left: 4px solid {border_color}; border-radius: 6px; margin-bottom: 20px; padding: 12px;">
            <div style="font-weight: bold; font-size: 18px; margin-bottom: 8px; color: {border_color};">
                📦 {type_name}
                <span style="font-size: 12px; color: #94a3b8;"> ({kind})</span>
            </div>
            <div style="margin-left: 20px;">
        ''')
        
        if not info['fields']:
            html_parts.append('<div style="color: #64748b; font-style: italic;">No fields</div>')
        else:
            for field in info['fields']:
                field_name = field['name']
                target = field['target']
                display_type = field['display_type']
                
                if target and target in type_map:
                    html_parts.append(f'''
                    <div style="margin: 6px 0; display: flex; align-items: baseline;">
                        <span style="color: #60a5fa; min-width: 140px; display: inline-block;">{field_name}</span>
                        <span style="color: #22c55e; margin: 0 8px;">→</span>
                        <span style="color: #fcd34d; font-weight: bold;">{target}</span>
                        <span style="color: #94a3b8; margin-left: 8px;">{display_type}</span>
                    </div>
                    ''')
                else:
                    html_parts.append(f'''
                    <div style="margin: 6px 0; display: flex; align-items: baseline;">
                        <span style="color: #60a5fa; min-width: 140px; display: inline-block;">{field_name}</span>
                        <span style="color: #94a3b8; margin: 0 8px;">:</span>
                        <span style="color: #f97316;">{display_type}</span>
                    </div>
                    ''')
        
        html_parts.append('</div></div>')
    
    html_parts.append('</div>')
    
    final_html = f'''
    <div style="background: #0b1120; padding: 20px; border-radius: 12px; max-height: 700px; overflow-y: auto;">
        {''.join(html_parts)}
    </div>
    '''
    return final_html, None

# ---------- Initialize database ----------
init_db(DB_PATH)

# ---------- Sidebar navigation ----------
st.sidebar.title("🔍 Cyber Threat Detection")
page = st.sidebar.radio("Navigate", ("Threat Scanner", "History Dashboard", "GraphQL Schema Visualizer"))
st.sidebar.markdown("---")
st.sidebar.markdown("**Final Year Project**  \nYusuf Ejaz, Prakash Kumar, Anmol Kumar, Narayan Mahato")

# ========== PAGE 1: THREAT SCANNER ==========
if page == "Threat Scanner":
    st.markdown("<div class='app-title'>🛡️ Unified Threat Scanner</div>", unsafe_allow_html=True)
    st.markdown("<div class='muted'>Select a tab below to analyze URLs, text, or file hashes using local AI models.</div>", unsafe_allow_html=True)

    tab_url, tab_text, tab_hash = st.tabs(["🌐 URL Scanner", "📝 Text Scanner", "🔑 File Hash Scanner"])

    # ---------- URL Scanner Tab ----------
    with tab_url:
        st.markdown("### 🔍 Analyze a Suspicious URL")
        st.markdown("Paste any URL (with or without http://) – the system extracts lexical features and uses a trained ML model to detect phishing/malicious pages.")
        
        url_input = st.text_area(
            "URL to scan",
            height=100,
            placeholder="Example: https://suspicious-site.com/login\nor: paypal.com.verify-account.xyz",
            key="url_input"
        )
        
        if st.button("🔎 Scan URL", key="scan_url_btn"):
            if not url_input.strip():
                st.warning("Please enter a URL to scan.")
            else:
                if url_model is None:
                    st.error("URL model not available. Please check models directory.")
                else:
                    # Ensure URL has scheme for feature extraction (fallback)
                    url_to_scan = url_input.strip()
                    if not url_to_scan.startswith(('http://', 'https://')):
                        url_to_scan = 'http://' + url_to_scan
                    
                    feats = extract_url_features(url_to_scan)
                    with st.expander("🔧 Extracted features (debug)"):
                        st.json(feats)
                    
                    result = scan_url(url_to_scan)
                    if result:
                        color = "red" if result["is_malicious"] else "green"
                        verdict = "⚠️ MALICIOUS" if result["is_malicious"] else "✅ SAFE"
                        st.markdown(f"<div class='result-box'><h3 style='color:{color}; margin:0;'>{verdict}</h3><p>Threat Score: {result['confidence']*100:.0f}%</p></div>", unsafe_allow_html=True)
                        
                        with st.expander("📊 Why this decision? (XAI)"):
                            try:
                                explanation = explain_url(url_to_scan)
                                for feat, val in explanation:
                                    st.write(f"- **{feat}** → {val:.4f}")
                            except Exception as e:
                                st.write(f"Explanation unavailable: {e}")
                        
                        # Save to history
                        save_scan(DB_PATH, "URL", url_input.strip(), verdict, result["confidence"])
                    else:
                        st.error("Scan failed. Check model or input.")

    # ---------- Text Scanner Tab ----------
    with tab_text:
        st.markdown("### 📝 Analyze Suspicious Text")
        st.markdown("Paste any message, email, or comment – the model detects harmful content like phishing, scams, or abusive language.")
        
        text_input = st.text_area(
            "Text to analyze",
            height=150,
            placeholder="Example: You have won a lottery! Click here to claim your prize.\nor: Your account will be suspended unless you verify immediately.",
            key="text_input"
        )
        
        if st.button("🔎 Scan Text", key="scan_text_btn"):
            if not text_input.strip():
                st.warning("Please enter some text to analyze.")
            else:
                if text_model is None or tfidf is None:
                    st.error("Text model or vectorizer not available.")
                else:
                    result = scan_text(text_input)
                    if result:
                        color = "red" if result["is_malicious"] else "green"
                        verdict = f"⚠️ {result['label']}" if result["is_malicious"] else "✅ SAFE"
                        st.markdown(f"<div class='result-box'><h3 style='color:{color}; margin:0;'>{verdict}</h3><p>Threat Score: {result['confidence']*100:.0f}%</p></div>", unsafe_allow_html=True)
                        
                        with st.expander("🔍 Top influential words (XAI)"):
                            try:
                                tokens = top_text_tokens(tfidf, text_model, text_input)
                                for tok, score in tokens:
                                    st.write(f"- **{tok}** → {score:.4f}")
                            except Exception as e:
                                st.write(f"Explanation unavailable: {e}")
                        
                        # Save to history (truncate long text for display)
                        save_scan(DB_PATH, "Text", text_input.strip()[:200], verdict, result["confidence"])
                    else:
                        st.error("Scan failed.")

    # ---------- File Hash Scanner Tab ----------
    with tab_hash:
        st.markdown("### 🔑 File Hash Lookup (SHA256)")
        st.markdown("Enter a SHA256 hash to check against our local malware database. Useful for verifying known malicious files.")
        
        hash_input = st.text_input(
            "SHA256 hash",
            placeholder="Example: 5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8",
            key="hash_input"
        )
        
        if st.button("🔎 Scan Hash", key="scan_hash_btn"):
            if not hash_input.strip():
                st.warning("Please enter a SHA256 hash.")
            else:
                # Basic validation (optional, but keeps user experience clean)
                hash_value = hash_input.strip().lower()
                if not re.fullmatch(r'[a-f0-9]{64}', hash_value):
                    st.warning("Invalid hash format. Please enter a 64-character hexadecimal SHA256 hash.")
                else:
                    result = scan_hash(hash_value)
                    color = "red" if result["is_malicious"] else "green"
                    if result["is_malicious"]:
                        verdict = f"⚠️ MALICIOUS (known malware: {result['label']})"
                    else:
                        verdict = "✅ UNKNOWN (not in local DB)"
                    
                    st.markdown(f"<div class='result-box'><h3 style='color:{color}; margin:0;'>{verdict}</h3><p>Threat Score: {result['confidence']*100:.0f}%</p></div>", unsafe_allow_html=True)
                    
                    # Save to history
                    save_scan(DB_PATH, "FileHash", hash_value, verdict, result["confidence"])

# ========== PAGE 2: HISTORY DASHBOARD ==========
elif page == "History Dashboard":
    st.markdown("<div class='app-title'>📊 Threat History Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='muted'>Past scan results stored locally – no external data leaves your machine.</div>", unsafe_allow_html=True)

    df_history = get_all_scans(DB_PATH)
    if df_history.empty:
        st.info("No scans yet. Go to Threat Scanner and run some tests.")
    else:
        df_history["timestamp_dt"] = pd.to_datetime(df_history["timestamp"])
        df_history["date"] = df_history["timestamp_dt"].dt.date
        total = len(df_history)
        malicious = df_history[df_history["verdict"].str.contains("MALICIOUS|⚠️", na=False)].shape[0]
        safe = total - malicious
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Scans", total)
        col2.metric("Malicious", malicious, delta=f"{malicious/total*100:.1f}%" if total>0 else "0%")
        col3.metric("Safe", safe)

        st.subheader("Threat Trends Over Time")
        trend = df_history.groupby(["date", "verdict"]).size().reset_index(name="count")
        if not trend.empty:
            fig_line = px.line(trend, x="date", y="count", color="verdict", title="Daily Threat Counts", markers=True,
                               color_discrete_map={"✅ SAFE": "lightgreen", "⚠️ MALICIOUS": "#ff6b6b"})
            fig_line.update_layout(plot_bgcolor="#1e293b", paper_bgcolor="#1e293b", font_color="white",
                                   xaxis=dict(showgrid=True, gridcolor="#334155"), yaxis=dict(showgrid=True, gridcolor="#334155"))
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Not enough data to show trends.")

        col_left, col_right = st.columns(2)
        with col_left:
            type_counts = df_history["input_type"].value_counts().reset_index()
            type_counts.columns = ["Input Type", "Count"]
            fig_pie = px.pie(type_counts, names="Input Type", values="Count", title="Scan Type Distribution", color_discrete_sequence=px.colors.qualitative.Set2)
            fig_pie.update_layout(plot_bgcolor="#1e293b", paper_bgcolor="#1e293b", font_color="white")
            st.plotly_chart(fig_pie, use_container_width=True)
        with col_right:
            verdict_counts = df_history["verdict"].value_counts().reset_index()
            verdict_counts.columns = ["Verdict", "Count"]
            fig_bar = px.bar(verdict_counts, x="Verdict", y="Count", color="Verdict", title="Verdict Summary",
                             color_discrete_map={"✅ SAFE": "lightgreen", "⚠️ MALICIOUS": "#ff6b6b"})
            fig_bar.update_layout(plot_bgcolor="#1e293b", paper_bgcolor="#1e293b", font_color="white",
                                  xaxis=dict(tickangle=45, gridcolor="#334155"), yaxis=dict(showgrid=True, gridcolor="#334155"))
            st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("Scan History")
        search = st.text_input("Search (input text or verdict)", "")
        filtered = df_history
        if search:
            filtered = df_history[df_history["input_text"].str.contains(search, case=False, na=False) |
                                  df_history["verdict"].str.contains(search, case=False, na=False)]
        st.dataframe(filtered[["timestamp", "input_type", "input_text", "verdict", "confidence"]], use_container_width=True)
        csv = filtered.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download History as CSV", csv, "threat_history.csv", "text/csv")

# ========== PAGE 3: GRAPHQL SCHEMA VISUALIZER ==========
elif page == "GraphQL Schema Visualizer":
    st.markdown("<div class='app-title'>🔮 GraphQL Schema Visualizer</div>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style="background: #1e293b; padding: 12px; border-radius: 8px; margin-bottom: 16px; color: #e0e0e0;">
        <b>📖 What you're looking at:</b><br/>
        • Each <span style="color:#3b82f6; font-weight:bold;">blue box</span> represents an <b>object, interface, or union type</b> in the GraphQL schema.<br/>
        • Inside each box, <span style="color:#60a5fa;">field names</span> are listed.<br/>
        • <span style="color:#22c55e;">➡️ Arrow →</span> means the field returns <b>another object type</b> (clickable name).<br/>
        • Fields without arrows return <b>simple values</b> (e.g., <span style="color:#f97316;">String, Int, Boolean</span>).<br/>
        • You can scroll the diagram – all types are shown in a hierarchical list.
    </div>
    """, unsafe_allow_html=True)

    intro_json = st.text_area("Paste introspection JSON here", height=250, placeholder='{"data": {"__schema": {...}}}')
    if st.button("Visualize Schema"):
        if not intro_json.strip():
            st.warning("Please paste a valid introspection JSON.")
        else:
            with st.spinner("Building tree diagram..."):
                html_content, error = build_tree_html(intro_json)
            if error:
                st.error(f"Error: {error}")
            else:
                st.components.v1.html(html_content, height=750, scrolling=True)
                st.success("✅ Schema tree generated. Arrows (→) show connections between objects.")