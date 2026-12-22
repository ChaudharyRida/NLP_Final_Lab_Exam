# Task 6: streamlit run app.py
import joblib
import pandas as pd
import streamlit as st
from preprocess import clean

st.set_page_config(page_title="News Topic Classifier")
st.title("News topic classifier")
st.write("Categories: Computer Graphics, Hockey, Medicine, Space, Middle East Politics")

model = st.cache_resource(joblib.load)("model.joblib")
text = st.text_area("Paste English text", height=180)

if st.button("Predict category"):
    cleaned = clean(text)
    if not cleaned or not model[0].transform([cleaned]).nnz:
        st.warning("No known words found. Enter a longer English sentence.")
    else:
        probs = model.predict_proba([cleaned])[0]
        st.success(f"Predicted category: {model.classes_[probs.argmax()]} ({probs.max():.0%})")
        st.bar_chart(pd.Series(probs, index=model.classes_))
        st.caption(f"Processed text: {cleaned}")
