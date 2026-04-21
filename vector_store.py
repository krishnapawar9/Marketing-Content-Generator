import os
import streamlit as st
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# ✅ Cache embeddings (LOAD ONLY ONCE)
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
    )


# ✅ Cache vector DB also (VERY IMPORTANT)
@st.cache_resource
def create_vector_store():
    with open("data/marketing_examples.txt", "r") as f:
        text = f.read()

    splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=50)
    docs = splitter.split_text(text)

    embeddings = load_embeddings()   # ✅ use cached embeddings

    db = FAISS.from_texts(docs, embeddings)
    return db