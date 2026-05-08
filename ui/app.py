import streamlit as st
import os
import sys
import time
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Reading Comprehension Quiz System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
sys.path.insert(0, os.path.join(BASE_DIR, "ui"))

from components.inference_helper import (
    load_all_models,
    run_full_inference,
    verify_answer,
    load_random_race_sample,
    get_default_article
)


@st.cache_resource
def get_models():
    models, errors = load_all_models(BASE_DIR)
    return models, errors


def init_session_state():
    default_sample = get_default_article()
    defaults = {
        "screen":       1,
        "article":      "",
        "question":     default_sample["question"],
        "options":      {
            "A": default_sample["A"],
            "B": default_sample["B"],
            "C": default_sample["C"],
            "D": default_sample["D"]
        },
        "correct_key":  default_sample["answer"],
        "hints": [
            "Hint 1 (General): Think about what the passage says about natural processes on Earth.",
            "Hint 2 (Specific): The passage mentions a specific percentage related to oxygen production.",
            "Hint 3 (Near Answer): Look for the sentence that directly states what fraction of oxygen the Amazon produces."
        ],
        "hints_shown":  [],
        "user_answer":  None,
        "checked":      False,
        "result":       None,
        "confidence":   0.0,
        "latency":      0.0,
        "session_log":  [],
        "model_a_log":  [],
        "model_b_log":  [],
        "race_sample":  None
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def show_sidebar(models, errors):
    with st.sidebar:
        st.title("📚 Quiz System")
        st.caption("AI-Powered Reading Comprehension")
        st.markdown("---")

        st.subheader("🗺️ Navigation")
        nav_items = {
            "📝 1. Article Input": 1,
            "❓ 2. Quiz View":     2,
            "💡 3. Hint Panel":    3,
            "📊 4. Analytics":     4
        }
        for label, num in nav_items.items():
            active = "→ " if st.session_state.screen == num else "   "
            if st.button(f"{active}{label}", use_container_width=True):
                st.session_state.screen = num
                st.rerun()

        st.markdown("---")
        st.subheader("🤖 Model Status")
        status_map = {
            "vectorizer":  "OHE Vectorizer",
            "lr":          "Logistic Regression",
            "svm":         "SVM",
            "nb":          "Naive Bayes",
            "dist_ranker": "Distractor Ranker",
            "hint_ranker": "Hint Ranker"
        }
        all_ok = True
        for key, label in status_map.items():
            if models.get(key) is not None:
                st.markdown(f"✅ {label}")
            else:
                st.markdown(f"❌ {label}")
                all_ok = False

        if all_ok:
            st.success("All models loaded.")
        else:
            st.warning("Some models missing.")

        if errors:
            with st.expander("⚠️ Load Warnings"):
                for e in errors:
                    st.caption(e)

        st.markdown("---")
        st.caption("FAST-NUCES AI Project — Spring 2026")
        st.caption("Classical ML | One-Hot Encoding")


def screen_1(models):
    st.title("📝 Step 1 — Enter a Reading Passage")
    st.markdown("Paste a passage, upload a .txt file, or load a random RACE sample.")
    st.markdown("---")

    col1, col2 = st.columns([3, 1])

    with col2:
        st.subheader("Quick Options")

        if st.button("🎲 Random RACE Sample", use_container_width=True):
            with st.spinner("Loading random sample..."):
                sample, err = load_random_race_sample(BASE_DIR)
                if sample:
                    st.session_state.article     = sample["article"]
                    st.session_state.race_sample = sample
                    st.success("✅ Sample loaded.")
                else:
                    st.error("Could not load sample. Is train.csv in data/raw/?")

        if st.button("📄 Load Example Article", use_container_width=True):
            default = get_default_article()
            st.session_state.article     = default["article"]
            st.session_state.race_sample = None
            st.success("✅ Example article loaded.")

        st.markdown("---")
        uploaded = st.file_uploader(
            "Upload .txt file",
            type=["txt"],
            help="Plain text file with your reading passage."
        )
        if uploaded:
            try:
                content = uploaded.read().decode("utf-8")
                st.session_state.article     = content
                st.session_state.race_sample = None
                st.success(f"✅ Loaded — {len(content.split())} words.")
            except Exception as e:
                st.error(f"Could not read file: {str(e)}")

        st.markdown("---")
        st.subheader("ℹ️ Tips")
        st.info(
            "• Use 50–500 words for best results\n"
            "• English text only\n"
            "• The system uses classical ML (no neural networks)"
        )

    with col1:
        article_input = st.text_area(
            "Reading Passage",
            value=st.session_state.article,
            height=350,
            placeholder="Paste your reading passage here...",
            help="Enter an English reading passage. The system will generate a multiple-choice question."
        )

        word_count = len(article_input.split()) if article_input.strip() else 0

        wc_col, _ = st.columns([1, 3])
        with wc_col:
            if word_count == 0:
                st.caption("📝 Word count: 0")
            elif word_count < 20:
                st.caption(f"⚠️ Word count: {word_count} (too short)")
            elif word_count > 800:
                st.caption(f"⚠️ Word count: {word_count} (very long — may be slow)")
            else:
                st.caption(f"✅ Word count: {word_count}")

        st.markdown("---")
        sub_col, clr_col = st.columns([2, 1])

        with sub_col:
            submit = st.button(
                "🚀 Generate Quiz",
                type="primary",
                use_container_width=True,
                disabled=(word_count < 5)
            )

        with clr_col:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.article     = ""
                st.session_state.race_sample = None
                st.rerun()

        if word_count < 5 and word_count > 0:
            st.error("❌ Passage too short. Please enter at least 5 words.")

        if submit:
            if not article_input.strip():
                st.error("❌ Please enter a reading passage before submitting.")
            elif word_count < 5:
                st.error("❌ Passage is too short. Please enter at least 5 words.")
            else:
                st.session_state.article = article_input
                race_sample = st.session_state.race_sample

                with st.spinner("⏳ Generating question, options, and hints... This may take a few seconds."):
                    start_time = time.time()
                    results    = run_full_inference(article_input, models)
                    elapsed    = time.time() - start_time

                if results.get("error"):
                    st.error(f"❌ Generation failed: {results['error']}")
                    st.warning("Make sure all model files are loaded (check sidebar).")
                    st.info("You can still use Screen 2 with the default example question.")
                else:
                    # ── FIX: if this was a RACE sample, use the ORIGINAL question
                    # and options instead of the ML-generated ones.
                    # Only hints come from inference (RACE has no reference hints).
                    if race_sample is not None:
                        st.session_state.question    = race_sample["question"]
                        st.session_state.options     = {
                            "A": race_sample["A"],
                            "B": race_sample["B"],
                            "C": race_sample["C"],
                            "D": race_sample["D"]
                        }
                        st.session_state.correct_key = race_sample["answer"]
                    else:
                        # Custom pasted text — use ML-generated question
                        st.session_state.question    = results["question"]
                        st.session_state.options     = results["options"]
                        st.session_state.correct_key = results["correct_key"]

                    # Hints always come from inference (generated from article)
                    st.session_state.hints       = results["hints"]
                    st.session_state.hints_shown = []
                    st.session_state.user_answer = None
                    st.session_state.checked     = False
                    st.session_state.result      = None
                    st.session_state.confidence  = 0.0
                    st.session_state.latency     = elapsed

                    st.session_state.session_log.append({
                        "article_words": word_count,
                        "question":      st.session_state.question[:80],
                        "latency_sec":   round(elapsed, 3)
                    })

                    if elapsed < 10:
                        st.success(f"✅ Quiz generated in {elapsed:.2f}s.")
                    else:
                        st.warning(f"⚠️ Quiz generated in {elapsed:.2f}s (above 10s target).")

                    st.session_state.screen = 2
                    st.rerun()

    if st.session_state.race_sample:
        with st.expander("📋 RACE Original Q&A (for comparison)"):
            s = st.session_state.race_sample
            st.write("**Question:**", s["question"])
            for k in ["A","B","C","D"]:
                marker = "✅" if k == s["answer"] else "  "
                st.write(f"{marker} **{k}:** {s[k]}")


def screen_2(models):
    st.title("❓ Step 2 — Answer the Quiz")
    st.markdown("---")

    if not st.session_state.question:
        st.warning("⚠️ No question available.")
        st.info("Go to Screen 1 to enter a passage and generate a quiz.")
        if st.button("← Go to Screen 1"):
            st.session_state.screen = 1
            st.rerun()
        return

    with st.expander("📄 Reading Passage", expanded=False):
        passage = st.session_state.article
        if passage:
            st.write(passage[:1000] + ("..." if len(passage) > 1000 else ""))
        else:
            st.info("Using default example article.")

    st.markdown("---")
    st.subheader("Question")
    st.markdown(f"### {st.session_state.question}")
    st.markdown("---")

    st.subheader("Select Your Answer")

    options     = st.session_state.options
    option_keys = ["A","B","C","D"]

    user_choice = st.radio(
        "Choose one:",
        option_keys,
        format_func=lambda k: f"  {k}:  {options.get(k, 'N/A')}",
        index=None,
        key="quiz_radio"
    )

    if user_choice:
        st.session_state.user_answer = user_choice

    st.markdown("---")
    c1, c2, c3 = st.columns([2, 2, 1])

    with c1:
        check_btn = st.button(
            "✅ Check Answer",
            type="primary",
            use_container_width=True,
            disabled=(st.session_state.user_answer is None)
        )

    with c2:
        if st.button("💡 Get a Hint", use_container_width=True):
            st.session_state.screen = 3
            st.rerun()

    with c3:
        if st.button("← Back", use_container_width=True):
            st.session_state.screen = 1
            st.rerun()

    if st.session_state.user_answer is None:
        st.caption("👆 Select an option above to enable Check Answer.")

    if check_btn and st.session_state.user_answer:
        selected_key    = st.session_state.user_answer
        selected_option = options.get(selected_key, "")
        correct_key     = st.session_state.correct_key
        correct_option  = options.get(correct_key, "")

        with st.spinner("🔍 Verifying answer with ensemble model..."):
            article  = st.session_state.article or get_default_article()["article"]
            question = st.session_state.question
            pred, confidence, latency = verify_answer(
                article, question, selected_option, models
            )

        is_correct = (selected_key == correct_key)
        st.session_state.checked    = True
        st.session_state.result     = is_correct
        st.session_state.confidence = confidence

        st.session_state.model_a_log.append({
            "question":    question[:60],
            "selected":    selected_key,
            "correct":     correct_key,
            "is_correct":  is_correct,
            "confidence":  round(confidence, 4),
            "latency_sec": round(latency, 3)
        })

    if st.session_state.checked:
        st.markdown("---")
        st.subheader("Result")
        is_correct  = st.session_state.result
        confidence  = st.session_state.confidence
        correct_key = st.session_state.correct_key

        if is_correct:
            st.markdown(
                f"<div style='background:#d4edda;padding:20px;border-radius:10px;"
                f"border-left:6px solid #28a745'>"
                f"<h3 style='color:#155724'>🎉 CORRECT!</h3>"
                f"<p style='color:#155724'>You selected <strong>{st.session_state.user_answer}</strong>: "
                f"{options.get(st.session_state.user_answer,'')}</p>"
                f"<p style='color:#155724'>Model confidence: <strong>{confidence*100:.1f}%</strong></p>"
                f"</div>", unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div style='background:#f8d7da;padding:20px;border-radius:10px;"
                f"border-left:6px solid #dc3545'>"
                f"<h3 style='color:#721c24'>❌ INCORRECT</h3>"
                f"<p style='color:#721c24'>You selected <strong>{st.session_state.user_answer}</strong>: "
                f"{options.get(st.session_state.user_answer,'')}</p>"
                f"<p style='color:#721c24'>Model confidence it was wrong: <strong>{(1-confidence)*100:.1f}%</strong></p>"
                f"</div>", unsafe_allow_html=True
            )

        st.markdown("---")
        st.subheader("All Options")
        for k in option_keys:
            text = options.get(k, "")
            if k == correct_key:
                bg, icon, note = "#d4edda", "✅", " ← Correct Answer"
            elif k == st.session_state.user_answer and not is_correct:
                bg, icon, note = "#f8d7da", "❌", " ← Your Choice"
            else:
                bg, icon, note = "#f8f9fa", "  ", ""
            st.markdown(
                f"<div style='background:{bg};padding:10px;border-radius:6px;margin:4px 0'>"
                f"{icon} <strong>{k}:</strong> {text}<em>{note}</em></div>",
                unsafe_allow_html=True
            )

        st.markdown("---")
        col_hint, col_new = st.columns(2)
        with col_hint:
            if st.button("💡 View Hints", use_container_width=True):
                st.session_state.screen = 3
                st.rerun()
        with col_new:
            if st.button("🔄 New Article", use_container_width=True):
                st.session_state.screen = 1
                st.rerun()


def screen_3(models):
    st.title("💡 Step 3 — Hints")
    st.markdown("Hints are revealed one at a time. Use all three to unlock the answer.")
    st.markdown("---")

    if not st.session_state.question:
        st.warning("⚠️ No quiz loaded.")
        st.info("Go to Screen 1 first.")
        if st.button("← Go to Screen 1"):
            st.session_state.screen = 1
            st.rerun()
        return

    with st.expander("❓ Current Question", expanded=True):
        st.markdown(f"**{st.session_state.question}**")
        st.markdown("---")
        for k in ["A","B","C","D"]:
            st.write(f"**{k}:** {st.session_state.options.get(k,'')}")

    st.markdown("---")
    st.subheader("Graduated Hints")

    hints       = st.session_state.hints
    hints_shown = st.session_state.hints_shown
    n_shown     = len(hints_shown)

    labels = ["Hint 1 — General Clue", "Hint 2 — More Specific", "Hint 3 — Near Answer"]
    colors = ["#fff3cd", "#cce5ff", "#d4edda"]
    icons  = ["🔵", "🟡", "🟢"]

    for i in range(3):
        if i < n_shown:
            raw = hints[i] if i < len(hints) else f"Hint {i+1}: Read the passage carefully."
            for prefix in [
                "Hint 1 (General): ", "Hint 2 (Specific): ",
                "Hint 3 (Near Answer): ", "Hint 1: ", "Hint 2: ", "Hint 3: "
            ]:
                raw = raw.replace(prefix, "")
            st.markdown(
                f"<div style='background:{colors[i]};padding:15px;border-radius:8px;"
                f"margin:8px 0;border-left:5px solid #6c757d'>"
                f"<strong>{icons[i]} {labels[i]}</strong><br><br>{raw[:250]}</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div style='background:#f8f9fa;padding:15px;border-radius:8px;"
                f"margin:8px 0;border:2px dashed #dee2e6;color:#adb5bd'>"
                f"🔒 {labels[i]} — not yet revealed</div>",
                unsafe_allow_html=True
            )

    st.markdown("---")
    b1, b2, b3 = st.columns(3)

    with b1:
        if n_shown < 3:
            if st.button(f"💡 Show Hint {n_shown+1}", type="primary", use_container_width=True):
                st.session_state.hints_shown.append(f"Hint {n_shown+1}")
                st.rerun()
        else:
            st.success("✅ All hints revealed.")

    with b2:
        if st.button("← Back to Quiz", use_container_width=True):
            st.session_state.screen = 2
            st.rerun()

    with b3:
        if st.button("🔄 New Article", use_container_width=True):
            st.session_state.screen = 1
            st.rerun()

    st.markdown("---")

    sys_src = os.path.join(BASE_DIR, "src")
    if sys_src not in sys.path:
        sys.path.insert(0, sys_src)

    from hint_generator import check_reveal_answer_allowed
    reveal_ok = check_reveal_answer_allowed(hints_shown)

    progress = n_shown / 3
    st.progress(progress)
    st.caption(
        f"{n_shown}/3 hints shown — "
        f"{'🔓 Reveal Answer unlocked!' if reveal_ok else f'🔒 Use {3-n_shown} more hint(s) to unlock Reveal Answer'}"
    )

    if reveal_ok:
        st.markdown("---")
        st.subheader("🔓 Reveal Answer")
        st.warning("You have seen all hints. You may now reveal the correct answer.")

        if st.button("🔓 Reveal Correct Answer", type="primary", use_container_width=True):
            ck  = st.session_state.correct_key
            opt = st.session_state.options.get(ck, "")
            st.markdown(
                f"<div style='background:#d4edda;padding:20px;border-radius:10px;"
                f"border-left:6px solid #28a745'>"
                f"<h3 style='color:#155724'>✅ Correct Answer</h3>"
                f"<p style='color:#155724;font-size:18px'><strong>{ck}:</strong> {opt}</p>"
                f"</div>", unsafe_allow_html=True
            )
            st.session_state.model_b_log.append({
                "question":        st.session_state.question[:60],
                "hints_used":      3,
                "correct_key":     ck,
                "answer_revealed": True
            })
    else:
        st.info(f"🔒 Reveal Answer locked — use {3-n_shown} more hint(s).")


def screen_4(models):
    st.title("📊 Step 4 — Analytics Dashboard")
    st.markdown("Model performance, latency tracking, and session export.")
    st.markdown("---")

    

    # ── Resolve paths robustly — try local Colab path first, then Drive ──
    def find_csv(filename):
        candidates = [
            os.path.join(BASE_DIR, "data", "processed", filename),
            f"/content/race_rc_project/data/processed/{filename}",
            f"/content/drive/MyDrive/race_rc_project/data/processed/{filename}",
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Model A", "🎯 Model B", "⏱️ Latency", "📋 Session Log"
    ])

    # ── TAB 1: MODEL A ────────────────────────────────────────────────────
    with tab1:
        st.subheader("Model A — Answer Verification (Session)")
        model_a_log = st.session_state.get("model_a_log", [])

        if model_a_log:
            try:
                log_df  = pd.DataFrame(model_a_log)
                total   = len(log_df)
                correct = int(log_df["is_correct"].sum())
                acc     = correct / total
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Answered", total)
                c2.metric("Correct",        correct)
                c3.metric("Wrong",          total - correct)
                c4.metric("Session Acc.",   f"{acc*100:.1f}%")
            except Exception as e:
                st.error(f"Session log error: {e}")
        else:
            st.info("Answer questions in Screen 2 to see live session metrics.")

        st.markdown("---")
        st.subheader("Trained Model Comparison (Test Set)")

        path_a = find_csv("model_a_results.csv")
        if path_a:
            try:
                df = pd.read_csv(path_a)
                st.dataframe(df, use_container_width=True)

                if "macro_f1" in df.columns and "model" in df.columns:
                    fig = px.bar(
                        df, x="model", y="macro_f1",
                        color="model", text="macro_f1",
                        title="Macro F1 Score by Model",
                        labels={"macro_f1": "Macro F1", "model": "Model"}
                    )
                    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
                    fig.update_layout(showlegend=False, height=380, yaxis_range=[0, 1])
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning(f"Expected columns 'model' and 'macro_f1'. Found: {df.columns.tolist()}")
            except Exception as e:
                st.error(f"Error loading model_a_results.csv: {e}")
        else:
            st.warning("model_a_results.csv not found in data/processed/")

        st.markdown("---")
        st.subheader("Unsupervised Model Results")

        path_u = find_csv("unsupervised_results.csv")
        if path_u:
            try:
                df_u = pd.read_csv(path_u)
                st.dataframe(df_u, use_container_width=True)

                # Build a simple bar chart from value_1 column
                if "model" in df_u.columns and "value_1" in df_u.columns:
                    fig2 = px.bar(
                        df_u, x="model", y="value_1",
                        color="model", text="value_1",
                        title="Unsupervised Models — Primary Metric",
                        labels={"value_1": "Score", "model": "Model"}
                    )
                    fig2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
                    fig2.update_layout(showlegend=False, height=320)
                    st.plotly_chart(fig2, use_container_width=True)
            except Exception as e:
                st.error(f"Error loading unsupervised_results.csv: {e}")
        else:
            st.info("unsupervised_results.csv not found.")

        st.markdown("---")
        st.subheader("NLG Evaluation — BLEU / ROUGE / METEOR")

        path_nlg = find_csv("nlg_evaluation_results.csv")
        if path_nlg:
            try:
                nlg_df = pd.read_csv(path_nlg)
                st.dataframe(nlg_df, use_container_width=True)

                metrics_present = [
                    c for c in ["bleu", "rouge1", "rouge2", "rougeL", "meteor"]
                    if c in nlg_df.columns
                ]
                if metrics_present and "label" in nlg_df.columns:
                    melted = nlg_df.melt(
                        id_vars=["label"],
                        value_vars=metrics_present,
                        var_name="Metric",
                        value_name="Score"
                    )
                    fig3 = px.bar(
                        melted, x="Metric", y="Score",
                        color="label", barmode="group",
                        text="Score",
                        title="NLG Evaluation — BLEU / ROUGE / METEOR"
                    )
                    fig3.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                    fig3.update_layout(height=400, yaxis_range=[0, 1])
                    st.plotly_chart(fig3, use_container_width=True)

                st.caption(
                    "Low scores (0.05–0.25) are expected for classical ML template generation. "
                    "Neural models achieve 0.3–0.6. See report for full discussion."
                )
            except Exception as e:
                st.error(f"Error loading NLG results: {e}")
        else:
            st.info(
                "NLG evaluation not run yet. "
                "Run the NLG evaluation cell in colab_setup.ipynb to generate BLEU/ROUGE/METEOR scores."
            )

    # ── TAB 2: MODEL B ────────────────────────────────────────────────────
    with tab2:
        st.subheader("Model B — Distractor & Hint Generation")
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("#### Distractor Ranker")
            path_d = find_csv("model_b_distractor_results.csv")
            if path_d:
                try:
                    df_d = pd.read_csv(path_d)
                    for _, row in df_d.iterrows():
                        st.metric("Accuracy",  f"{float(row.get('accuracy',  0)):.4f}")
                        st.metric("Precision", f"{float(row.get('precision', 0)):.4f}")
                        st.metric("Recall",    f"{float(row.get('recall',    0)):.4f}")
                        st.metric("F1 Score",  f"{float(row.get('f1',        0)):.4f}")
                except Exception as e:
                    st.error(f"Error: {e}")
            else:
                st.info("Run distractor training to see metrics.")

        with c2:
            st.markdown("#### Hint Ranker")
            path_h = find_csv("model_b_hint_results.csv")
            if path_h:
                try:
                    df_h = pd.read_csv(path_h)
                    for _, row in df_h.iterrows():
                        r2 = float(row.get("value", 0))
                        st.metric("R² Score", f"{r2:.4f}")
                        if r2 < 0:
                            st.warning(
                                "R² is negative — model performs worse than predicting "
                                "the mean. Retrain with sample_size=3000 to improve."
                            )
                        elif r2 < 0.1:
                            st.caption("Low R² is expected for classical ML sentence ranking.")
                        else:
                            st.success("R² is acceptable for classical ML.")
                    st.caption("R²=1.0 is perfect. R²=0.0 = baseline mean prediction.")
                except Exception as e:
                    st.error(f"Error: {e}")
            else:
                st.info("Run hint training to see metrics.")

        if st.session_state.get("model_b_log"):
            st.markdown("---")
            st.subheader("Session Hint Usage")
            try:
                st.dataframe(
                    pd.DataFrame(st.session_state.model_b_log),
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error rendering hint log: {e}")

    # ── TAB 3: LATENCY ────────────────────────────────────────────────────
    with tab3:
        st.subheader("Inference Latency")
        session_log = st.session_state.get("session_log", [])

        if session_log:
            try:
                log_df  = pd.DataFrame(session_log)
                avg_lat = log_df["latency_sec"].mean()
                max_lat = log_df["latency_sec"].max()
                min_lat = log_df["latency_sec"].min()

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Inferences", len(log_df))
                c2.metric("Avg Latency",      f"{avg_lat:.2f}s")
                c3.metric("Max Latency",      f"{max_lat:.2f}s")
                c4.metric("Min Latency",      f"{min_lat:.2f}s")

                if max_lat < 10:
                    st.success("✅ All inferences under 10 second requirement.")
                else:
                    st.warning("⚠️ Some inferences exceeded 10s limit.")

                log_df["#"] = range(1, len(log_df) + 1)
                fig = px.line(
                    log_df, x="#", y="latency_sec",
                    title="Latency per Inference",
                    labels={"#": "Inference #", "latency_sec": "Seconds"},
                    markers=True
                )
                fig.add_hline(
                    y=10, line_dash="dash",
                    line_color="red",
                    annotation_text="10s limit"
                )
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

                st.dataframe(
                    log_df[["#", "latency_sec", "article_words", "question"]],
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Latency chart error: {e}")
        else:
            st.info("Generate quizzes in Screen 1 to track latency here.")

    # ── TAB 4: SESSION LOG ────────────────────────────────────────────────
    with tab4:
        st.subheader("Full Session Log & Export")

        s_log = st.session_state.get("session_log", [])
        a_log = st.session_state.get("model_a_log", [])
        b_log = st.session_state.get("model_b_log", [])

        c1, c2, c3 = st.columns(3)
        c1.metric("Quizzes Generated", len(s_log))
        c2.metric("Answers Checked",   len(a_log))
        c3.metric("Hints Used",        len(b_log))

        st.markdown("---")

        try:
            if s_log:
                st.subheader("Inference Log")
                st.dataframe(pd.DataFrame(s_log), use_container_width=True)
            if a_log:
                st.subheader("Answer Verification Log")
                st.dataframe(pd.DataFrame(a_log), use_container_width=True)
            if b_log:
                st.subheader("Hint Usage Log")
                st.dataframe(pd.DataFrame(b_log), use_container_width=True)
        except Exception as e:
            st.error(f"Log display error: {e}")

        st.markdown("---")
        st.subheader("Export")

        export_rows = []
        for entry in s_log:
            r = {"log_type": "inference"}
            r.update(entry)
            export_rows.append(r)
        for entry in a_log:
            r = {"log_type": "model_a"}
            r.update(entry)
            export_rows.append(r)
        for entry in b_log:
            r = {"log_type": "model_b"}
            r.update(entry)
            export_rows.append(r)

        if export_rows:
            try:
                csv_data = pd.DataFrame(export_rows).to_csv(index=False)
                st.download_button(
                    "⬇️ Download Session CSV",
                    data=csv_data,
                    file_name="quiz_session_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Export error: {e}")
        else:
            st.info("Use the app to generate data, then export here.")

        st.markdown("---")
        if st.button("🗑️ Clear All Session Data", use_container_width=True):
            st.session_state.session_log = []
            st.session_state.model_a_log = []
            st.session_state.model_b_log = []
            st.success("Session cleared.")
            st.rerun()


def main():
    init_session_state()
    models, errors = get_models()
    show_sidebar(models, errors)

    screen = st.session_state.screen
    if screen == 1:
        screen_1(models)
    elif screen == 2:
        screen_2(models)
    elif screen == 3:
        screen_3(models)
    elif screen == 4:
        screen_4(models)


if __name__ == "__main__":
    main()
