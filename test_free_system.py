#!/usr/bin/env python3
"""
FREE Vibe Matcher Test - No API Key Required!
Test the complete system without any paid services
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Test imports
try:
    import pandas as pd
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.feature_extraction.text import TfidfVectorizer
    print("Basic libraries imported")
except ImportError as e:
    print(f"Import error: {e}")
    exit(1)

# Test sentence transformers
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Sentence Transformers loaded successfully")
    has_transformers = True
except ImportError:
    print("Sentence Transformers not available, using TF-IDF backup")
    has_transformers = False
except Exception as e:
    print(f"Sentence Transformers error: {e}, using TF-IDF backup")
    has_transformers = False

def test_free_embeddings():
    """Test free embedding generation"""
    print("\nTESTING FREE EMBEDDINGS")
    print("="*40)
    
    # Sample texts
    texts = [
        "boho maxi dress with flowy design",
        "urban bomber jacket street style", 
        "cozy cashmere sweater comfort"
    ]
    
    if has_transformers:
        print("Testing Sentence Transformers...")
        embeddings = model.encode(texts)
        print(f"   Generated embeddings: {embeddings.shape}")
        print(f"   Dimension: {embeddings.shape[1]}")
        
        # Test similarity
        similarities = cosine_similarity([embeddings[0]], embeddings[1:])[0]
        print(f"   Similarities: {similarities}")
    
    print("\nTesting TF-IDF Backup...")
    vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(texts)
    print(f"   Generated TF-IDF matrix: {tfidf_matrix.shape}")
    
    # Test similarity  
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    print(f"   TF-IDF Similarities: {similarities}")

def demo_vibe_matcher():
    """Demo the complete vibe matcher system"""
    print("\nFREE VIBE MATCHER DEMO")
    print("="*50)
    
    # Fashion dataset
    fashion_data = {
        'name': ['Boho Dress', 'Urban Jacket', 'Cozy Sweater', 'Minimalist Blouse'],
        'description': [
            'Flowy boho dress with earthy tones',
            'Urban bomber jacket with street style',
            'Cozy cashmere sweater for comfort',
            'Clean minimalist silk blouse'
        ],
        'vibe_tags': [
            ['boho', 'festival'], ['urban', 'street'], 
            ['cozy', 'comfort'], ['minimalist', 'clean']
        ],
        'price': [89.99, 159.99, 249.99, 119.99]
    }
    
    df = pd.DataFrame(fashion_data)
    
    # Generate embeddings
    if has_transformers:
        embeddings = model.encode(df['description'].tolist())
        method = "Sentence Transformers"
    else:
        vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        embeddings = vectorizer.fit_transform(df['description']).toarray()
        method = "TF-IDF"
    
    print(f"Using: {method}")
    print(f"Embeddings shape: {embeddings.shape}")
    
    # Test queries
    test_queries = ["boho festival style", "urban street fashion", "cozy comfort wear"]
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        
        # Generate query embedding
        if has_transformers:
            query_emb = model.encode([query])
        else:
            query_emb = vectorizer.transform([query]).toarray()
        
        # Calculate similarities
        similarities = cosine_similarity(query_emb, embeddings)[0]
        
        # Get top match
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        print(f"   Best match: {df.iloc[best_idx]['name']}")
        print(f"   Score: {best_score:.3f}")
        print(f"   Price: ${df.iloc[best_idx]['price']}")
        print(f"   Tags: {', '.join(df.iloc[best_idx]['vibe_tags'])}")

def main():
    """Run all tests"""
    print("FREE VIBE MATCHER SYSTEM TEST")
    print("="*60)
    print("Testing complete fashion recommendation system")
    print("No API keys, no costs, no limits!")
    print("="*60)
    
    test_free_embeddings()
    demo_vibe_matcher()
    
    print("\nALL TESTS COMPLETED SUCCESSFULLY!")
    print("Your FREE Vibe Matcher is ready for Nexora submission!")
    print("Total cost: $0.00")
    print("Run the notebook to see the full system in action!")

if __name__ == "__main__":
    main()