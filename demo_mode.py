#!/usr/bin/env python3
"""
Demo mode for Vibe Matcher without API calls
Creates mock embeddings for demonstration
"""
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

print("VIBE MATCHER - DEMO MODE (No API Required)")
print("="*60)
print("This demo uses mock embeddings to show the system functionality")
print("Add your OpenAI credits to use real embeddings!")
print("="*60)

# Mock fashion data
fashion_data = {
    'name': [
        'Boho Maxi Dress', 'Urban Bomber Jacket', 'Cozy Cashmere Sweater',
        'Minimalist Silk Blouse', 'Vintage Denim Jacket', 'Athletic Crop Top',
        'Elegant Evening Gown', 'Grunge Plaid Shirt'
    ],
    'description': [
        'Flowy maxi dress with intricate embroidery and bohemian patterns',
        'Sleek black bomber jacket with metallic accents and urban design',
        'Ultra-soft cashmere sweater in warm neutral tones',
        'Clean-lined silk blouse featuring minimalist design',
        'Authentic vintage denim jacket with distressed details',
        'High-performance athletic crop top with bold colors',
        'Sophisticated evening gown with elegant draping',
        'Oversized plaid flannel shirt with grunge aesthetic'
    ],
    'price': [89.99, 159.99, 249.99, 119.99, 79.99, 45.99, 399.99, 59.99],
    'vibe_tags': [
        ['boho', 'festival', 'free-spirited'],
        ['urban', 'street', 'modern'],
        ['cozy', 'comfort', 'warm'],
        ['minimalist', 'professional', 'clean'],
        ['vintage', 'casual', 'classic'],
        ['athletic', 'energetic', 'bold'],
        ['elegant', 'formal', 'luxurious'],
        ['grunge', 'alternative', 'rebellious']
    ]
}

df = pd.DataFrame(fashion_data)

# Generate mock embeddings (normally from OpenAI)
np.random.seed(42)
mock_embeddings = np.random.randn(len(df), 1536)  # 1536 is OpenAI's embedding size

# Mock query processing
def mock_vibe_search(query, top_k=3):
    print(f"\nSearching for: '{query}'")
    
    # Generate mock query embedding
    query_embedding = np.random.randn(1, 1536)
    
    # Calculate similarities
    similarities = cosine_similarity(query_embedding, mock_embeddings)[0]
    
    # Get top matches
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    print(f"\nTOP {top_k} MATCHES:")
    for i, idx in enumerate(top_indices):
        score = similarities[idx]
        print(f"{i+1}. {df.iloc[idx]['name']} - Score: {score:.3f}")
        print(f"   ${df.iloc[idx]['price']} | Tags: {', '.join(df.iloc[idx]['vibe_tags'])}")
        print(f"   {df.iloc[idx]['description'][:80]}...")
        print()

# Demo queries
queries = ["energetic urban chic", "cozy winter vibes", "elegant minimalist style"]

for query in queries:
    mock_vibe_search(query)
    print("-" * 50)

print("Demo completed! Set up OpenAI billing to use real embeddings.")
print("The notebook structure is ready - just add your API credits!")