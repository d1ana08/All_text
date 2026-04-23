import streamlit as st
import requests

def check_emotion():
    st.title("Emotion")
    st.write("Напишите текст")

    text = st.text_area("Текст")

    if st.button("Ответ"):
        if not text.strip():
            st.warning("Текст не должен быть пустым")
        else:
            try:
                response = requests.post(
                    "http://127.0.0.1:8007/emotion/predict",
                    json={"word": text}
                )

                if response.status_code == 200:
                    result = response.json()
                    st.success(f"Эмоции: {', '.join(result['emotions'])}")
                    st.write(f"Перевод: {result['translated_text']}")
                else:
                    st.error(f"Ошибка сервера: {response.status_code}")
                    st.write(response.text)

            except requests.exceptions.ConnectionError:
                st.error("Не подключено к API")