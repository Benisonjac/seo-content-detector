from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import pandas as pd
import os

def create_quality_labels(df):
    """Create synthetic quality labels"""
    def assign_label(row):
        word_count = row['word_count']
        readability = row['flesch_reading_ease']

        # High quality: Long content with good readability
        if word_count > 1500 and 50 <= readability <= 70:
            return 'High'
        # Low quality: Short content or poor readability
        elif word_count < 500 or readability < 30:
            return 'Low'
        # Medium: Everything else
        else:
            return 'Medium'

    df['quality_label'] = df.apply(assign_label, axis=1)

    print("\nQuality Label Distribution:")
    print(df['quality_label'].value_counts())

    return df

def train_quality_model(features_df):
    """Train quality classification model"""
    # Select features
    feature_cols = ['word_count', 'sentence_count', 'flesch_reading_ease']
    X = features_df[feature_cols]
    y = features_df['quality_label']

    # Train/test split (70/30)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    print("\n" + "="*50)
    print("MODEL PERFORMANCE")
    print("="*50)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nOverall Accuracy: {accuracy:.2f}")

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nTop Features:")
    for idx, row in feature_importance.iterrows():
        print(f"{idx+1}. {row['feature']} (importance: {row['importance']:.2f})")

    # Baseline comparison
    baseline_pred = ['High' if wc > 1500 else 'Low' if wc < 500 else 'Medium'
                     for wc in X_test['word_count']]
    baseline_accuracy = accuracy_score(y_test, baseline_pred)
    print(f"\nBaseline Accuracy: {baseline_accuracy:.2f}")
    print(f"Improvement: +{(accuracy - baseline_accuracy):.2f}")

    # Save model
    # Create directory if it doesn't exist
    output_dir = 'models'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    with open(os.path.join(output_dir, 'quality_model.pkl'), 'wb') as f:
        pickle.dump(model, f)
    print("\nModel saved to models/quality_model.pkl")
    return model

# Load features and create labels
features_df = pd.read_csv('data/features.csv')
features_df = create_quality_labels(features_df)

# Train model
model = train_quality_model(features_df)