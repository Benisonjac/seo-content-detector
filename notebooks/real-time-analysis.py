import requests
import json
import textstat
from bs4 import BeautifulSoup
import pickle
import numpy as np
import os

def analyze_url(url):
    """Real-time analysis of any URL"""
    try:
        # Scrape URL
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)

        if response.status_code != 200:
            return {'error': f'Failed to fetch URL: Status {response.status_code}'}

        # Parse HTML
        soup = BeautifulSoup(response.text, 'lxml')

        # Remove scripts and styles
        for script in soup(["script", "style"]):
            script.decompose()

        # Extract text
        body_text = ""
        for tag in soup.find_all(['p', 'article', 'main']):
            body_text += tag.get_text(separator=' ', strip=True) + " "
        body_text = ' '.join(body_text.split())

        # Calculate features
        word_count = len(body_text.split())
        sentence_count = textstat.sentence_count(body_text)
        flesch_score = textstat.flesch_reading_ease(body_text) if word_count > 0 else 0
        is_thin = word_count < 500

        # Load model and predict
        # Create directory if it doesn't exist
        output_dir = 'models'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        model_path = os.path.join(output_dir, 'quality_model.pkl')
        if not os.path.exists(model_path):
             return {'error': f'Model file not found at {model_path}'}

        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        features = np.array([[word_count, sentence_count, flesch_score]])
        quality_label = model.predict(features)[0]

        # Return results
        return {
            'url': url,
            'word_count': word_count,
            'sentence_count': sentence_count,
            'readability': round(flesch_score, 1),
            'quality_label': quality_label,
            'is_thin': is_thin,
            'similar_to': []  # Optional: compare with existing dataset
        }
    except Exception as e:
        return {'error': f'Error analyzing URL: {str(e)}'}

# Test the function
result = analyze_url("https://en.wikipedia.org/wiki/FIFA_World_Cup")
print(json.dumps(result, indent=2))