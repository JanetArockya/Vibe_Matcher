# Vibe Matcher: FREE AI-Powered Fashion Recommendation System

## Quick Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. No API Key Required! FREE
This system is **completely FREE** and works offline:
- No OpenAI API key needed
- No billing setup required  
- No usage limits
- Runs entirely on your machine

### 3. Run the Notebook
Open `vibe_matcher_notebook.ipynb` in Jupyter Notebook or VS Code and run all cells.

### 4. Test the System
```bash
python test_free_system.py
```

## System Overview

This prototype demonstrates a **100% FREE** semantic fashion recommendation system that matches user "vibe queries" to products using:

- **FREE Sentence Transformers**: Free, high-quality embeddings via Hugging Face
- **TF-IDF Vectorizer**: Backup method, always available  
- **Cosine Similarity**: Measure semantic similarity between queries and products
- **Performance Analytics**: Comprehensive metrics and visualizations

## Key Features

FREE & Offline: No API costs, no internet required after initial model download  
High Quality: Sentence Transformers provide excellent semantic understanding  
Fast Response: Sub-second query processing  
Robust Backup: TF-IDF fallback ensures system always works  
Comprehensive Evaluation: Performance metrics and visualizations  
Production Ready: Edge case handling and scalability considerations  

## Embedding Methods

### Primary: Sentence Transformers
- **Model**: `all-MiniLM-L6-v2` (22MB, very fast)
- **Quality**: Excellent semantic understanding
- **Speed**: ~384-dimensional embeddings in <100ms
- **Cost**: FREE (runs locally)

### Backup: TF-IDF Vectorizer  
- **Quality**: Good for keyword matching
- **Speed**: Extremely fast
- **Reliability**: Always available, no dependencies
- **Cost**: FREE (built into scikit-learn)  

## Sample Queries
- "energetic urban chic"
- "cozy winter vibes" 
- "elegant minimalist style"
- "romantic vintage charm"

## Architecture for Production Scale

Future improvements for Nexora deployment:
- **FREE Chroma Vector DB**: Free vector database for millions of products
- **Model Fine-tuning**: Train custom fashion models with free compute
- **Hybrid Search**: Combine semantic + traditional search
- **Real-time Analytics**: Performance monitoring and optimization
- **A/B Testing**: Continuous improvement of recommendations

**Total Operational Cost: $0.00** - Perfect for startups and scale!

This system demonstrates how AI can transform fashion discovery through natural language understanding - **completely free and with no dependencies on paid APIs**.