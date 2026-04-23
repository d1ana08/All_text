import streamlit as st
import requests

def check_imdb():
    st.title("IMDB Dataset of 50K Movie Reviews")
    st.write("Напишите текст")

    text = st.text_area("Текст")

    if st.button("Ответ"):
        if not text.strip():
            st.warning("Текст не должен быть пустым")
        else:
            try:
                response = requests.post(
                    "http://127.0.0.1:8007/imdb/predict",
                    json={"text": text}
                )

                if response.status_code == 200:
                    result = response.json()
                    st.success(f"Ответ: {result['label']}")
                else:
                    st.error("Server не отвечает")
            except requests.exceptions.ConnectionError:
                st.error("Не подключено к API")