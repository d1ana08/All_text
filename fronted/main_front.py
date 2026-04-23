import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from mysite.fronted.front import check_ag
from mysite.fronted.front_imdb import check_imdb
from mysite.fronted.front_emotion import check_emotion


with st.sidebar:
    name = st.radio('ML Models', ['Info', 'Ag_news', 'IMDB', 'Goemotions'])


if name == 'Info':
    st.title('Welcome')
    st.text('AG News Classification Dataset - AG News')
    st.text('IMDB - IMDB')
    st.text('Goemotions - Goemotions')


elif name == 'Ag_news':
    check_ag()

elif name == 'IMDB':
    check_imdb()

elif name == 'Goemotions':
    check_emotion()