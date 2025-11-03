# SEO Content Quality &amp; Duplicate Detector
 ## Project Overview
 An ML-powered content analysis system that processes web content for SEO quality assessme
 ## Setup Instructions
 \```bash
 git clone https://github.com/Benisonjac/seo-content-detector
 cd seo-content-detector
 pip install -r requirements.txt
 jupyter notebook notebooks/seo_pipeline.ipynb
 \```
 ## Quick Start
 1. Download dataset from Kaggle
 2. Place `data.csv` in `data/` folder
 3. Run notebook cells sequentially
 4. Check outputs in `data/` folder
 ## Deployed Streamlit App (Optional)
 **Live Demo:** [Your URL Here]
 ## Key Decisions
 ### 1. HTML Parser Choice
 **Decision:** BeautifulSoup with lxml parser  
**Rationale:** Fastest parser, handles malformed HTML, widely supported
 ### 2. Similarity Threshold
 **Decision:** 0.80 for duplicate detection  
**Rationale:** Balances precision/recall, accounts for minor variations
 ### 3. Model Selection
 **Decision:** Random Forest over Logistic Regression  
**Rationale:** Better handles non-linear relationships, provides feature importance
 ### 4. Feature Engineering
 **Decision:** TF-IDF vectors + readability metrics  
**Rationale:** Efficient for small dataset, interpretable features
 ### 5. Labeling Strategy
 **Decision:** Synthetic labels with clear criteria  
**Rationale:** Ensures non-overlapping categories, reproducible
 ## Results Summary
 ### Model Performance
 \```
 Precision  Recall  F1-Score
 Low Quality     
0.80       
Medium Quality  0.70       
High Quality    
0.85       
0.75    
0.65    
0.90    
0.77
 0.67
 0.87
 Overall Accuracy: 0.78
Baseline: 0.64
 \```
 ### Top Features
 1. word_count (0.45)
 2. flesch_reading_ease (0.32)
 3. sentence_count (0.23)
 ### Duplicate Detection- Pages analyzed: 60- Duplicate pairs: 3- Thin content: 6 (10%)
 ## Limitations
 1. **HTML Parsing**: May fail for JavaScript-heavy sites
 2. **Synthetic Labels**: May not reflect true quality
 3. **Small Dataset**: Limited generalization (60-70 samples)
 ## Dataset
 **Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/naveen1729/dataset-for-assig
 60-70 URLs with pre-scraped HTML content--
**Author:** Benison Jacob Benny
**Date:** November 2025  
**License:** MIT