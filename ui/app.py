import streamlit as st
import os
import sys
import time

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
        "screen":       1,
        "article":      "",
        "question":     "",
        "options":      {},
        "correct_key":  "",
        "hints":        [],
        "hints_shown":  [],
        "user_answer":  None,
        "checked":      False,
        "result":       None,
        "latency":      0.0,
        "session_log":  [],
        "race_sample":  None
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
            "📝 1. Article Input":     1,
            "❓ 2. Quiz View":         2,
            "💡 3. Hint Panel":        3,
            "📊 4. Analytics":         4
        }
        for label, num in screens.items():
            if st.button(label, use_container_width=True):
                st.session_state.screen = num

        st.markdown("---")
        st.subheader("Model Status")
        key_models = ["vectorizer", "lr", "svm", "nb", "dist_ranker", "hint_ranker"]
        for name in key_models:
            status = "✅" if models.get(name) is not None else "❌"
            st.write(f"{status} {name}")

        if errors:
            with st.expander("⚠️ Model Load Warnings"):
                for e in errors:
                    st.warning(e)


def screen_1(models):
    st.title("📝 Step 1 — Enter a Reading Passage")
    st.markdown("Paste a reading passage below, upload a text file, or load a random sample from the RACE dataset.")
    st.markdown("---")

    col1, col2 = st.columns([3, 1])

    with col2:
        st.subheader("Quick Load")
        if st.button("🎲 Load Random RACE Sample", use_container_width=True):
            with st.spinner("Loading sample..."):
                sample, err = load_random_race_sample(BASE_DIR)
                if sample:
                    st.session_state.article     = sample["article"]
                    st.session_state.race_sample = sample
                    st.success("Sample loaded.")
                else:
                    st.error("Could not load sample. Check data/raw/train.csv.")

        st.markdown("---")
        st.subheader("Upload File")
        uploaded = st.file_uploader(
            "Upload .txt file",
            type=["txt"],
            help="Upload a plain text file containing a reading passage."
        )
        if uploaded is not None:
            content = uploaded.read().decode("utf-8")
            st.session_state.article = content
            st.success(f"File loaded — {len(content.split())} words.")

    with col1:
        article_input = st.text_area(
            "Reading Passage",
            value=st.session_state.article,
            height=350,
            placeholder="Paste your reading passage here...",
            help="The passage should be at least 50 words for best results."
        )

        word_count = len(article_input.split()) if article_input.strip() else 0
        st.caption(f"Word count: {word_count}")

        if word_count < 20 and word_count > 0:
            st.warning("Passage is very short. Please use at least 50 words for good questions.")

        st.markdown("---")

        submit_col, clear_col = st.columns([2, 1])

        with submit_col:
            submit_clicked = st.button(
                "🚀 Generate Quiz",
                type="primary",
                use_container_width=True,
                disabled=(word_count < 5)
            )

        with clear_col:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.article     = ""
                st.session_state.race_sample = None
                st.rerun()

        if submit_clicked:
            if not article_input.strip():
                st.error("Please enter a reading passage before submitting.")
            elif word_count < 5:
                st.error("Passage is too short. Please enter at least 5 words.")
            else:
                st.session_state.article = article_input

                with st.spinner("Generating question, distractors, and hints..."):
                    results = run_full_inference(article_input, models)

                if results.get("error"):
                    st.error(f"Error during inference: {results['error']}")
                    st.info("Tip: Make sure all model files are present in the models/ folder.")
                else:
                    st.session_state.question    = results["question"]
                    st.session_state.options     = results["options"]
                    st.session_state.correct_key = results["correct_key"]
                    st.session_state.hints       = results["hints"]
                    st.session_state.hints_shown = []
                    st.session_state.user_answer = None
                    st.session_state.checked     = False
                    st.session_state.result      = None
                    st.session_state.latency     = results["latency"]

                    log_entry = {
                        "article_words": word_count,
                        "question":      results["question"][:80],
                        "latency":       round(results["latency"], 3)
                    }
                    st.session_state.session_log.append(log_entry)

                    st.success(f"Quiz generated in {results['latency']:.2f} seconds.")
                    st.session_state.screen = 2
                    st.rerun()

    if st.session_state.race_sample:
        with st.expander("📋 View RACE Sample Details"):
            sample = st.session_state.race_sample
            st.write("**Original Question:**", sample["question"])
            st.write("**Options:**")
            for key in ["A","B","C","D"]:
                marker = "✅" if key == sample["answer"] else "  "
                st.write(f"{marker} **{key}:** {sample[key]}")


def main():
    init_session_state()
    models, errors = get_models()
    show_sidebar(models, errors)

    if st.session_state.screen == 1:
        screen_1(models)
    elif st.session_state.screen == 2:
        st.info("Screen 2 (Quiz View) coming in Step 17. Use sidebar to navigate back.")
        if st.button("← Back to Article Input"):
            st.session_state.screen = 1
            st.rerun()
    elif st.session_state.screen == 3:
        st.info("Screen 3 (Hint Panel) coming in Step 18.")
    elif st.session_state.screen == 4:
        st.info("Screen 4 (Analytics) coming in Step 19.")


if __name__ == "__main__":
    main()