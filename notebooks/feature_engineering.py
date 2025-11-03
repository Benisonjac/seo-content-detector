import textstat
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
def extract_features(df):
   """Extract features from text content"""
   features_list = []

   for idx, row in df.iterrows():
       text = row['body_text']

       # Basic metrics
       word_count = len(text.split())
       sentence_count = textstat.sentence_count(text)

       # Readability score
       flesch_score = textstat.flesch_reading_ease(text) if word_count > 0 else 0

       features_list.append({
           'url': row['url'],
           'word_count': word_count,
           'sentence_count': sentence_count,
           'flesch_reading_ease': flesch_score
       })

   return pd.DataFrame(features_list)
def extract_keywords(df, top_n=5):
   """Extract top keywords using TF-IDF"""
   vectorizer = TfidfVectorizer(
       max_features=100,
       stop_words='english',
       ngram_range=(1, 2)
   )

   tfidf_matrix = vectorizer.fit_transform(df['body_text'])
   feature_names = vectorizer.get_feature_names_out()

   keywords_list = []
   for i in range(tfidf_matrix.shape[0]):
       doc_scores = tfidf_matrix[i].toarray()[0]
       top_indices = doc_scores.argsort()[-top_n:][::-1]
       top_keywords = [feature_names[idx] for idx in top_indices
                      if doc_scores[idx] > 0]
       keywords_list.append('|'.join(top_keywords))

   return keywords_list
# Load extracted content
df = pd.read_csv('data/extracted_content.csv')
# Extract basic features
features_df = extract_features(df)
# Extract keywords
keywords = extract_keywords(df, top_n=5)
features_df['top_keywords'] = keywords
# Create TF-IDF embeddings for duplicate detection
vectorizer = TfidfVectorizer(max_features=500, stop_words='english', min_df=1)
tfidf_matrix = vectorizer.fit_transform(df['body_text'])
# Save features
features_df.to_csv('data/features.csv', index=False)
print("Features saved to data/features.csv")