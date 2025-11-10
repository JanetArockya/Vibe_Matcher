#!/usr/bin/env python3
"""
Quick test to verify OpenAI API key is working
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Test API connection
def test_api_connection():
    try:
        # Get API key
        api_key = os.getenv('OPENAI_API_KEY')
        
        if not api_key:
            print("❌ No API key found in .env file")
            return False
            
        if api_key == "your_openai_api_key_here":
            print("❌ Please replace the placeholder with your actual API key")
            return False
            
        # Initialize client
        client = OpenAI(api_key=api_key)
        
        # Test with a simple embedding
        response = client.embeddings.create(
            input="test connection",
            model="text-embedding-ada-002"
        )
        
        if response.data:
            print("✅ OpenAI API connection successful!")
            print(f"📏 Embedding dimension: {len(response.data[0].embedding)}")
            print("🎯 Ready to run the Vibe Matcher notebook!")
            return True
        else:
            print("❌ API call failed - no data returned")
            return False
            
    except Exception as e:
        print(f"❌ API connection failed: {str(e)}")
        print("💡 Check your API key and internet connection")
        return False

if __name__ == "__main__":
    print("🧪 Testing OpenAI API Connection...")
    print("="*40)
    test_api_connection()