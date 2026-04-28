# HybridRAG for Customer Complaint Classification

An end-to-end local Retrieval-Augmented Generation (RAG) system designed to classify customer complaints intelligently without relying on expensive paid LLM APIs.

This project showcases a modern AI engineering stack combining robust machine learning algorithms and local large language models.

## Tech Stack
- **Backend**: Python
- **Local LLM**: Llama 3.2 (via Ollama)
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **Local Embeddings**: HuggingFace Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Keyword Search**: scikit-learn (TF-IDF)
- **Frontend UI**: Streamlit
- **Data Manipulation**: pandas, numpy

## Features
- **100% Local**: No API keys required, no rate limit errors, and complete data privacy.
- **Hybrid Search Architecture**: 
  - *Semantic Search* captures the contextual meaning of complaints using vector embeddings.
  - *Keyword Search* captures exact hard-matches for specific terms.
  - Scores are combined dynamically using Reciprocal Rank Fusion methodologies.
- **Structured LLM Output**: Forces Llama 3.2 to output reliable, structured JSON (Category, Urgency, Reasoning, Resolution) rather than freeform text.

## How to Run Locally

### Prerequisites
1. Download and install [Ollama](https://ollama.com/).
2. Open your terminal and pull the LLM model:
   ```bash
   ollama pull llama3.2
   ```

### Installation
1. Clone the repository and navigate to the directory.
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

The application will launch in your browser. The first time you submit a query, it will take a few seconds to download the embedding weights. Subsequent queries will be lightning fast!
