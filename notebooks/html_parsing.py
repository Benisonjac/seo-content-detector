import pandas as pd
from bs4 import BeautifulSoup

def parse_html_content(html_content):
  """Parse HTML and extract meaningful text"""
  try:
    soup = BeautifulSoup(html_content, 'lxml')
    # Extract title
    title = soup.find('title')
    title_text = title.get_text().strip() if title else "No Title"
    # Remove script and style elements
    for script in soup(["script", "style"]):
      script.decompose()
    # Extract body text from main content tags
    body_text = ""
    main_tags = soup.find_all(['p', 'article', 'main', 'section'])
    for tag in main_tags:
      body_text += tag.get_text(separator=' ', strip=True) + " "
    # Clean text
    body_text = ' '.join(body_text.split())
    # Calculate word count
    word_count = len(body_text.split())
    return {
      'title': title_text,
      'body_text': body_text,
      'word_count': word_count
    }
  except Exception as e:
    print(f"Error parsing HTML: {e}")
    return {'title': 'Error', 'body_text': '', 'word_count': 0}

# Process dataset
df = pd.read_csv('data/data.csv')
results = []
for idx, row in df.iterrows():
  print(f"Processing {idx+1}/{len(df)}: {row['url']}")
  parsed = parse_html_content(row['html_content'])
  results.append({
    'url': row['url'],
    'title': parsed['title'],
    'body_text': parsed['body_text'],
    'word_count': parsed['word_count']
  })

# Save results
result_df = pd.DataFrame(results)
result_df.to_csv('data/extracted_content.csv', index=False)
print(f"Saved {len(result_df)} documents to extracted_content.csv")