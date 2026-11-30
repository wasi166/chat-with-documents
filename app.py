"""Entry point for the UI. Run with:  streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="Chat with Documents", page_icon=":material/forum:", layout="wide")

pages = {
    "Overview": [
        st.Page("ui/home.py", title="Home", icon=":material/home:", default=True),
    ],
    "Build steps": [
        st.Page("ui/step_01_embeddings.py", title="01 · Embeddings", icon=":material/scatter_plot:"),
        # New steps are added here as they are built.
    ],
}

st.navigation(pages).run()
