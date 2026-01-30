# LangChain Retrievers

A comprehensive collection of examples demonstrating different retrieval techniques using LangChain for building RAG (Retrieval-Augmented Generation) applications.

## 📋 Overview

This repository showcases various retriever implementations in LangChain, from basic vector store retrievers to advanced techniques like multi-query and contextual compression retrieval.

## 🚀 Features

### Retrievers Implemented

1. **Vector Store Retriever** (`vector_stores_retriever.py`)
   - Basic FAISS vector store implementation
   - Document embedding with HuggingFace models
   - Similarity search with IPL player data

2. **Wikipedia Retriever** (`wikipedia_retriever.py`)
   - Direct Wikipedia content retrieval
   - Configurable top-k results
   - Multi-language support

3. **Multi-Query Retriever** (`multi_query_retriever.py`)
   - Generates multiple query variations using LLM
   - Improved retrieval accuracy
   - Health and energy-related document search

4. **MMR Retriever** (`mmr_retriever.py`)
   - Maximum Marginal Relevance algorithm
   - Balances similarity and diversity in results
   - Configurable lambda parameter for diversity control

5. **Contextual Compression Retriever** (`contextual_compression_retriever.py`)
   - Compresses retrieved documents using LLM
   - Extracts only relevant information
   - Reduces noise in retrieved content

## 📦 Installation

### Prerequisites

- Python 3.10+
- pip

### Setup

1. Clone the repository:
```bash
git clone <your-repo-url>
cd LangChain_Retrievers
```

2. Install required packages:
```bash
pip install langchain langchain-community langchain-core langchain-classic
pip install langchain-huggingface langchain-groq
pip install faiss-cpu sentence-transformers
pip install wikipedia python-dotenv
```

3. Create a `.env` file with your API keys:
```env
GROQ_API_KEY=your_groq_api_key_here
```

## 🎯 Usage

### Vector Store Retriever
```bash
python vector_stores_retriever.py
```
Demonstrates basic FAISS vector store with IPL player information.

### Wikipedia Retriever
```bash
python wikipedia_retriever.py
```
Fetches information directly from Wikipedia articles.

### Multi-Query Retriever
```bash
python multi_query_retriever.py
```
Uses LLM to generate multiple query variations for better retrieval.

### MMR Retriever
```bash
python mmr_retriever.py
```
Retrieves diverse results using Maximum Marginal Relevance.

### Contextual Compression Retriever
```bash
python contextual_compression_retriever.py
```
Compresses retrieved documents to extract only relevant information.

## 🛠️ Key Technologies

- **LangChain**: Framework for building LLM applications
- **FAISS**: Vector similarity search library
- **HuggingFace**: Embedding models (sentence-transformers)
- **Groq**: Fast LLM inference for query generation and compression
- **Wikipedia API**: Direct Wikipedia content access

## 📖 Concepts Covered

### Vector Store Retrievers
- Document embeddings
- Similarity search
- Metadata filtering

### Advanced Retrieval Techniques
- **Multi-Query**: Generate multiple perspectives of a query
- **MMR**: Balance relevance and diversity
- **Contextual Compression**: Extract only relevant portions

### Search Types
- Similarity search (default)
- MMR (Maximum Marginal Relevance)
- Threshold-based filtering

## 🔧 Configuration

### Embedding Model
All examples use `sentence-transformers/all-MiniLM-L6-v2` for embeddings. You can change it:
```python
embeddings = HuggingFaceEmbeddings(model_name="your-model-name")
```

### Retriever Parameters
- `k`: Number of documents to retrieve
- `lambda_mult`: MMR diversity parameter (0=max diversity, 1=max similarity)
- `search_type`: "similarity", "mmr", or "similarity_score_threshold"

## 📝 Example Output

```
------------------------------------------------
Document 1:
[Retrieved content based on your query]

------------------------------------------------
Document 2:
[Another relevant document]
```

## 🤝 Contributing

Feel free to open issues or submit pull requests for improvements!

## 📄 License

MIT License

## 🔗 Resources

- [LangChain Documentation](https://python.langchain.com/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [HuggingFace Sentence Transformers](https://www.sbert.net/)

## ⚠️ Important Notes

- The examples use `langchain_classic` package for retrievers (MultiQueryRetriever, ContextualCompressionRetriever)
- Make sure to have a valid Groq API key for LLM-based retrievers
- FAISS indices are created in-memory and not persisted by default

## 🎓 Learning Path

1. Start with `vector_stores_retriever.py` to understand basic concepts
2. Try `wikipedia_retriever.py` for API-based retrieval
3. Explore `mmr_retriever.py` for diversity in results
4. Advanced: `multi_query_retriever.py` and `contextual_compression_retriever.py`
