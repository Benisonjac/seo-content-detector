import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
def detect_duplicates(tfidf_matrix, df, threshold=0.80):
    """Detect duplicate content using cosine similarity"""
    # Compute similarity matrix
    similarity_matrix = cosine_similarity(tfidf_matrix)

    duplicate_pairs = []

    # Iterate through upper triangle
    for i in range(len(similarity_matrix)):
        for j in range(i+1, len(similarity_matrix)):
            similarity = similarity_matrix[i][j]

            if similarity >= threshold:
                duplicate_pairs.append({
                    'url1': df.iloc[i]['url'],
                    'url2': df.iloc[j]['url'],
                    'similarity': round(similarity, 4)
                })

    duplicates_df = pd.DataFrame(duplicate_pairs)

    # Save results
    if len(duplicates_df) > 0:
        duplicates_df.to_csv('data/duplicates.csv', index=False)
        print(f"Found {len(duplicates_df)} duplicate pairs")
    else:
        print("No duplicates found above threshold")
        pd.DataFrame(columns=['url1', 'url2', 'similarity']).to_csv(
            'data/duplicates.csv', index=False)
    return duplicates_df

def detect_thin_content(df, threshold=500):
    """Flag thin content pages"""
    df['is_thin'] = df['word_count'] < threshold
    thin_count = df['is_thin'].sum()
    thin_percentage = (thin_count / len(df)) * 100
    print(f"\nThin Content Detection:")
    print(f"Total pages: {len(df)}")
    print(f"Thin content pages: {thin_count} ({thin_percentage:.1f}%)")
    return df

# Run duplicate detection
duplicates_df = detect_duplicates(tfidf_matrix, df, threshold=0.80)

# Add thin content flag
features_df = detect_thin_content(features_df, threshold=500)

# Save features
features_df.to_csv('data/features2.csv', index=False)

# Print summary
print("\n" + "="*50)
print("DUPLICATE DETECTION SUMMARY")
print("="*50)
print(f"Total pages analyzed: {len(df)}")
print(f"Duplicate pairs found: {len(duplicates_df)}")
print(f"Thin content pages: {features_df['is_thin'].sum()}")
print("="*50)