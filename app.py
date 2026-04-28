import streamlit as st
import pandas as pd
from retrieval import HybridRetriever
from engine import ComplaintEngine

st.set_page_config(page_title="HybridRAG Customer Complaints", layout="wide")

st.title("Complaint Categorization via HybridRAG (Local Ollama)")
st.markdown("This app uses a combination of FAISS (Semantic) using Sentence Transformers, and TF-IDF (Keyword) to search historical complaints locally. Then, tests against Ollama's Llama 3.2 to generate structured classifications.")

@st.cache_resource
def get_system():
    retriever = HybridRetriever("data.csv")
    engine = ComplaintEngine()
    return retriever, engine

with st.spinner("Initializing local Embedding models and FAISS indexes... (First run may take a few seconds)"):
    retriever, engine = get_system()

st.success("System initialized! 100% Local Deployment.")

st.subheader("Submit a Complaint")
user_complaint = st.text_area("Customer Complaint", placeholder="e.g., I ordered a product last week but haven't received a tracking number yet. It's urgent!")

col1, col2 = st.columns([1, 1])
with col1:
    semantic_weight = st.slider("Semantic Search Weight", 0.0, 1.0, 0.7)
with col2:
    keyword_weight = st.slider("Keyword Search Weight", 0.0, 1.0, 0.3)

if st.button("Classify & Resolve", type="primary"):
    if user_complaint.strip():
        with st.spinner("Retrieving historical context..."):
            try:
                context = retriever.hybrid_search(user_complaint, k=4, semantic_weight=semantic_weight, keyword_weight=keyword_weight)
                
                st.write("### Retrieved Context")
                st.dataframe(pd.DataFrame(context))
                
                with st.spinner("Llama 3.2 Generating Structured Classification..."):
                    try:
                        classification = engine.classify_complaint(user_complaint, context)
                        
                        st.write("### AI Structured Output Classification")
                        st.json(classification)
                    except Exception as e:
                        st.error(f"Error calling Ollama: {e}")
            except Exception as e:
                st.error(f"Error during retrieval: {e}")
    else:
        st.warning("Please enter a complaint first.")
