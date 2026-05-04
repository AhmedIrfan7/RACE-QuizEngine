import streamlit as st
import os
import sys
import time
import pandas as pd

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
    load_random_race_sample
)


@st.cache_resource
def get_models():
    models, errors = load_all_models(BASE_DIR)
    return models, errors


def init_session_state():
    defaults = {
        "screen":        1,
        "article":       "",
        "question":      "",
        "options":       {},
        "correct_key":   "",
        "hints":         [],
        "hints_shown":   [],
        "user_answer":   None,
        "checked":       False,
        "result":        None,
        "confidence":    0.0,
        "latency":       0.0,
        "session_log":   [],
        "race_sample":   None,
        "model_a_log":   [],
        "model_b_log":   []
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def show_sidebar(models, errors):
    with st.sidebar:
        st.title("📚 Quiz System")
        st.markdown("---")

        st.subheader("Navigation")
        screens = {
            "📝 1. Article Input": 1,
            "❓ 2. Quiz View":     2,
            "💡 3. Hint Panel":    3,
            "📊 4. Analytics":     4
        }
        for label, num in screens.items():
            if st.button(label, use_container_width=True):
                st.session_state.screen = num
                st.rerun()

        st.markdown("---")
        st.subheader("Model Status")
        key_models = ["vectorizer", "lr", "svm", "nb", "dist_ranker", "hint_ranker"]
        for name in key_models:
            status = "✅" if models.get(name) is not None else "❌"
            st.write(f"{status} {name}")

        if errors:
            with st.expander("⚠️ Warnings"):
                for e in errors:
                    st.warning(e)


def screen_1(models):
    st.title("📝 Step 1 — Enter a Reading Passage")
    st.markdown("Paste a passage below, upload a .txt file, or load a random RACE sample.")
    st.markdown("---")

    col1, col2 = st.columns([3, 1])

    with col2:
        st.subheader("Quick Load")
        if st.button("🎲 Random RACE Sample", use_container_width=True):
            with st.spinner("Loading..."):
                sample, err = load_random_race_sample(BASE_DIR)
                if sample:
                    st.session_state.article     = sample["article"]
                    st.session_state.race_sample = sample
                    st.success("Sample loaded.")
                else:
                    st.error("Could not load. Check data/raw/train.csv")

        st.markdown("---")
        uploaded = st.file_uploader("Upload .txt", type=["txt"])
        if uploaded:
            content = uploaded.read().decode("utf-8")
            st.session_state.article = content
            st.success(f"Loaded — {len(content.split())} words.")

    with col1:
        article_input = st.text_area(
            "Reading Passage",
            value=st.session_state.article,
            height=350,
            placeholder="Paste your reading passage here..."
        )

        word_count = len(article_input.split()) if article_input.strip() else 0
        st.caption(f"Word count: {word_count}")

        if 0 < word_count < 20:
            st.warning("Passage is very short. Use at least 50 words for best results.")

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

        if submit:
            if not article_input.strip():
                st.error("Please enter a reading passage.")
            else:
                st.session_state.article = article_input
                with st.spinner("Generating question, options, and hints..."):
                    results = run_full_inference(article_input, models)

                if results.get("error"):
                    st.error(f"Inference error: {results['error']}")
                else:
                    st.session_state.question    = results["question"]
                    st.session_state.options     = results["options"]
                    st.session_state.correct_key = results["correct_key"]
                    st.session_state.hints       = results["hints"]
                    st.session_state.hints_shown = []
                    st.session_state.user_answer = None
                    st.session_state.checked     = False
                    st.session_state.result      = None
                    st.session_state.confidence  = 0.0
                    st.session_state.latency     = results["latency"]

                    st.session_state.session_log.append({
                        "article_words": word_count,
                        "question":      results["question"][:80],
                        "latency_sec":   round(results["latency"], 3)
                    })

                    st.success(f"Quiz ready in {results['latency']:.2f}s.")
                    st.session_state.screen = 2
                    st.rerun()

    if st.session_state.race_sample:
        with st.expander("📋 RACE Sample — Original Q&A"):
            s = st.session_state.race_sample
            st.write("**Question:**", s["question"])
            for k in ["A","B","C","D"]:
                marker = "✅" if k == s["answer"] else "  "
                st.write(f"{marker} **{k}:** {s[k]}")


def screen_2(models):
    st.title("❓ Step 2 — Answer the Quiz")
    st.markdown("---")

    if not st.session_state.question:
        st.warning("No question generated yet.")
        st.info("Go to Screen 1 to enter a passage and generate a quiz.")
        if st.button("← Go to Article Input"):
            st.session_state.screen = 1
            st.rerun()
        return

    with st.expander("📄 Reading Passage", expanded=False):
        st.write(st.session_state.article[:1000] +
                 ("..." if len(st.session_state.article) > 1000 else ""))

    st.markdown("---")
    st.subheader("Question")
    st.markdown(f"### {st.session_state.question}")
    st.markdown("---")

    st.subheader("Choose Your Answer")

    options      = st.session_state.options
    option_keys  = ["A", "B", "C", "D"]
    option_labels = [
        f"**{k}:** {options.get(k, '')}" for k in option_keys
    ]

    user_choice = st.radio(
        "Select one option:",
        option_keys,
        format_func=lambda k: f"{k}:  {options.get(k, '')}",
        index=None,
        key="quiz_radio"
    )

    if user_choice:
        st.session_state.user_answer = user_choice

    st.markdown("---")

    col_check, col_hint, col_back = st.columns([2, 2, 1])

    with col_check:
        check_clicked = st.button(
            "✅ Check Answer",
            type="primary",
            use_container_width=True,
            disabled=(st.session_state.user_answer is None)
        )

    with col_hint:
        if st.button("💡 Need a Hint?", use_container_width=True):
            st.session_state.screen = 3
            st.rerun()

    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.screen = 1
            st.rerun()

    if check_clicked and st.session_state.user_answer:
        selected_key    = st.session_state.user_answer
        selected_option = options.get(selected_key, "")
        correct_key     = st.session_state.correct_key
        correct_option  = options.get(correct_key, "")

        with st.spinner("Verifying answer..."):
            pred, confidence, latency = verify_answer(
                st.session_state.article,
                st.session_state.question,
                selected_option,
                models
            )

        is_correct = (selected_key == correct_key)

        st.session_state.checked    = True
        st.session_state.result     = is_correct
        st.session_state.confidence = confidence

        st.session_state.model_a_log.append({
            "question":      st.session_state.question[:60],
            "selected":      selected_key,
            "correct":       correct_key,
            "is_correct":    is_correct,
            "confidence":    round(confidence, 4),
            "latency_sec":   round(latency, 3)
        })

    if st.session_state.checked:
        st.markdown("---")
        st.subheader("Result")

        is_correct  = st.session_state.result
        confidence  = st.session_state.confidence
        correct_key = st.session_state.correct_key

        if is_correct:
            st.success("🎉 Correct! Well done!")
            st.markdown(
                f"<div style='background-color:#d4edda;padding:20px;"
                f"border-radius:10px;border-left:5px solid #28a745'>"
                f"<h3 style='color:#155724'>✅ Your answer is CORRECT</h3>"
                f"<p style='color:#155724'>You selected: <strong>{st.session_state.user_answer}</strong> — "
                f"{st.session_state.options.get(st.session_state.user_answer, '')}</p>"
                f"<p style='color:#155724'>Model confidence: <strong>{confidence*100:.1f}%</strong></p>"
                f"</div>",
                unsafe_allow_html=True
            )
        else:
            st.error("❌ Incorrect. Try the hints for guidance.")
            st.markdown(
                f"<div style='background-color:#f8d7da;padding:20px;"
                f"border-radius:10px;border-left:5px solid #dc3545'>"
                f"<h3 style='color:#721c24'>❌ Your answer is INCORRECT</h3>"
                f"<p style='color:#721c24'>You selected: <strong>{st.session_state.user_answer}</strong> — "
                f"{st.session_state.options.get(st.session_state.user_answer, '')}</p>"
                f"<p style='color:#721c24'>Model confidence it was wrong: <strong>{(1-confidence)*100:.1f}%</strong></p>"
                f"</div>",
                unsafe_allow_html=True
            )

        st.markdown("---")

        st.subheader("All Options")
        for k in ["A","B","C","D"]:
            opt_text = options.get(k, "")
            if k == correct_key:
                st.markdown(
                    f"<div style='background:#d4edda;padding:10px;"
                    f"border-radius:6px;margin:4px 0'>"
                    f"✅ <strong>{k}:</strong> {opt_text} <em>(Correct Answer)</em></div>",
                    unsafe_allow_html=True
                )
            elif k == st.session_state.user_answer and not is_correct:
                st.markdown(
                    f"<div style='background:#f8d7da;padding:10px;"
                    f"border-radius:6px;margin:4px 0'>"
                    f"❌ <strong>{k}:</strong> {opt_text} <em>(Your Choice)</em></div>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<div style='background:#f8f9fa;padding:10px;"
                    f"border-radius:6px;margin:4px 0'>"
                    f"&nbsp;&nbsp; <strong>{k}:</strong> {opt_text}</div>",
                    unsafe_allow_html=True
                )

        st.markdown("---")
        next_col, hint_col = st.columns(2)

        with next_col:
            if st.button("💡 View Hints", use_container_width=True):
                st.session_state.screen = 3
                st.rerun()

        with hint_col:
            if st.button("🔄 Try New Article", use_container_width=True):
                st.session_state.screen = 1
                st.rerun()


def screen_3(models):
    st.title("💡 Step 3 — Hints")
    st.markdown("Use hints to guide yourself toward the answer.")
    st.markdown("---")

    if not st.session_state.question:
        st.warning("No quiz loaded yet.")
        st.info("Go to Screen 1 to enter a passage and generate a quiz first.")
        if st.button("← Go to Article Input"):
            st.session_state.screen = 1
            st.rerun()
        return

    with st.expander("❓ View Question", expanded=True):
        st.markdown(f"**{st.session_state.question}**")
        st.markdown("---")
        options = st.session_state.options
        for k in ["A","B","C","D"]:
            st.write(f"**{k}:** {options.get(k,'')}")

    st.markdown("---")
    st.subheader("Graduated Hints")
    st.caption("Hints are revealed one at a time. Each hint is more specific than the last.")

    hints         = st.session_state.hints
    hints_shown   = st.session_state.hints_shown
    n_hints_shown = len(hints_shown)

    hint_labels = [
        "Hint 1 — General Clue",
        "Hint 2 — More Specific",
        "Hint 3 — Near Answer"
    ]

    hint_colors = [
        "#fff3cd",
        "#cce5ff",
        "#d4edda"
    ]

    hint_icons = ["🔵", "🟡", "🟢"]

    for i in range(3):
        if i < n_hints_shown:
            hint_text = hints[i] if i < len(hints) else f"Hint {i+1}: Read the passage carefully."
            clean_hint = hint_text.replace(f"Hint {i+1} (General): ", "")
            clean_hint = clean_hint.replace(f"Hint {i+1} (Specific): ", "")
            clean_hint = clean_hint.replace(f"Hint {i+1} (Near Answer): ", "")
            clean_hint = clean_hint.replace("Hint 1 (General): ", "")
            clean_hint = clean_hint.replace("Hint 2 (Specific): ", "")
            clean_hint = clean_hint.replace("Hint 3 (Near Answer): ", "")

            st.markdown(
                f"<div style='background:{hint_colors[i]};padding:15px;"
                f"border-radius:8px;margin:8px 0;"
                f"border-left:5px solid #6c757d'>"
                f"<strong>{hint_icons[i]} {hint_labels[i]}</strong><br><br>"
                f"{clean_hint[:250]}"
                f"</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div style='background:#f8f9fa;padding:15px;"
                f"border-radius:8px;margin:8px 0;"
                f"border:2px dashed #dee2e6;color:#adb5bd'>"
                f"🔒 {hint_labels[i]} — not yet revealed"
                f"</div>",
                unsafe_allow_html=True
            )

    st.markdown("---")

    btn_col1, btn_col2, btn_col3 = st.columns(3)

    with btn_col1:
        if n_hints_shown < 3:
            next_hint_num = n_hints_shown + 1
            if st.button(
                f"💡 Show Hint {next_hint_num}",
                type="primary",
                use_container_width=True
            ):
                st.session_state.hints_shown.append(f"Hint {next_hint_num}")
                st.rerun()
        else:
            st.success("All hints revealed.")

    with btn_col2:
        if st.button("← Back to Quiz", use_container_width=True):
            st.session_state.screen = 2
            st.rerun()

    with btn_col3:
        if st.button("🔄 New Article", use_container_width=True):
            st.session_state.screen = 1
            st.rerun()

    st.markdown("---")

    from hint_generator import check_reveal_answer_allowed
    reveal_allowed = check_reveal_answer_allowed(st.session_state.hints_shown)

    if reveal_allowed:
        st.subheader("Reveal Answer")
        st.warning("You have used all hints. You may now reveal the correct answer.")

        if st.button(
            "🔓 Reveal Correct Answer",
            type="primary",
            use_container_width=True
        ):
            correct_key    = st.session_state.correct_key
            correct_option = st.session_state.options.get(correct_key, "")

            st.markdown(
                f"<div style='background:#d4edda;padding:20px;"
                f"border-radius:10px;border-left:5px solid #28a745'>"
                f"<h3 style='color:#155724'>✅ Correct Answer</h3>"
                f"<p style='color:#155724;font-size:18px'>"
                f"<strong>{correct_key}:</strong> {correct_option}</p>"
                f"</div>",
                unsafe_allow_html=True
            )

            st.session_state.model_b_log.append({
                "question":      st.session_state.question[:60],
                "hints_used":    3,
                "correct_key":   correct_key,
                "answer_revealed": True
            })
    else:
        remaining = 3 - n_hints_shown
        st.info(
            f"🔒 Reveal Answer is locked. "
            f"Use {remaining} more hint{'s' if remaining > 1 else ''} to unlock it."
        )

    st.markdown("---")
    st.subheader("Hint Progress")

    progress_val = n_hints_shown / 3
    st.progress(progress_val)
    st.caption(f"{n_hints_shown}/3 hints revealed — "
               f"{'Reveal Answer unlocked ✅' if reveal_allowed else 'Keep going to unlock Reveal Answer 🔒'}")


def screen_4_placeholder():
    st.title("📊 Step 4 — Analytics")
    st.info("Screen 4 coming in Step 19.")
    if st.button("← Back"):
        st.session_state.screen = 1
        st.rerun()

def main():
    init_session_state()
    models, errors = get_models()
    show_sidebar(models, errors)

    if st.session_state.screen == 1:
        screen_1(models)
    elif st.session_state.screen == 2:
        screen_2(models)
    elif st.session_state.screen == 3:
        screen_3(models)
    elif st.session_state.screen == 4:
        screen_4_placeholder()


if __name__ == "__main__":
    main()