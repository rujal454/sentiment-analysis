# Amazon Reviews ABSA Project - Complete Implementation
# File: main.py

import os
import sys
import pandas as pd
import numpy as np
import kagglehub
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from datapreprocessing import AmazonReviewProcessor
from absa import ABSAModel, SimplifiedABSAModel

def download_and_setup_data():
    """Download and setup the Amazon reviews dataset"""
    print("📥 Downloading Amazon Reviews Dataset...")
    
    # Download latest version
    path = kagglehub.dataset_download("dongrelaxman/amazon-reviews-dataset")
    print(f"Path to dataset files: {path}")
    
    # Find CSV files in the downloaded path
    csv_files = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith('.csv'):
                csv_files.append(os.path.join(root, file))
    
    print(f"Found CSV files: {csv_files}")
    
    if not csv_files:
        print("❌ No CSV files found in the dataset")
        return None
    
    # Load the first CSV file (assuming it's the main reviews file)
    df = pd.read_csv(csv_files[0], encoding='latin-1', nrows=5000)  # Limit for demo
    print(f"✅ Loaded dataset with {len(df)} reviews")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())
    
    return df

def main():
    """Main function to run the complete ABSA pipeline"""
    print("🚀 Starting Amazon Reviews ABSA Analysis")
    print("="*50)
    
    # Step 1: Download and load data
    df = download_and_setup_data()
    if df is None:
        return
    
    # Step 2: Determine the correct column names
    text_column = None
    rating_column = None
    
    # Common column name variations
    text_candidates = ['reviewText', 'review_text', 'text', 'Review', 'comment', 'feedback']
    rating_candidates = ['overall', 'rating', 'score', 'Rating', 'stars']
    
    for col in text_candidates:
        if col in df.columns:
            text_column = col
            break
    
    for col in rating_candidates:
        if col in df.columns:
            rating_column = col
            break
    
    # If not found, try to detect automatically
    if text_column is None:
        # Find column with longest text content
        text_lengths = {col: df[col].astype(str).str.len().mean() for col in df.columns if df[col].dtype == 'object'}
        if text_lengths:
            text_column = max(text_lengths, key=text_lengths.get)
    
    if rating_column is None:
        # Find numeric column that looks like ratings (1-5 range)
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                if df[col].min() >= 1 and df[col].max() <= 5:
                    rating_column = col
                    break
    
    print(f"📝 Detected text column: {text_column}")
    print(f"⭐ Detected rating column: {rating_column}")
    
    if text_column is None:
        print("❌ Could not find text column. Please check your dataset.")
        return
    
    # Step 3: Data Preprocessing
    print("\n🔄 Step 1: Data Preprocessing")
    processor = AmazonReviewProcessor()
    
    processed_data = processor.process_reviews_dataset(
        df, 
        text_column=text_column, 
        rating_column=rating_column,
        max_samples=1000  # Limit for demo
    )
    
    print(f"✅ Processed {len(processed_data)} aspect-sentiment pairs from {len(df)} reviews")
    
    # Save processed data
    processed_data.to_csv('processed_reviews.csv', index=False)
    print("💾 Saved processed data to 'processed_reviews.csv'")
    
    # Step 4: ABSA Analysis
    print("\n🧠 Step 2: ABSA Analysis")
    
    try:
        # Try to use the advanced model first
        print("Attempting to load advanced ABSA model...")
        absa_model = ABSAModel()
        model_type = "Advanced"
    except Exception as e:
        print(f"⚠️  Advanced model failed ({e}), using simplified model...")
        absa_model = SimplifiedABSAModel()
        model_type = "Simplified"
    
    # Get unique reviews for analysis
    unique_reviews = processed_data[['review_id', 'cleaned_text']].drop_duplicates()
    print(f"🔍 Analyzing {len(unique_reviews)} unique reviews with {model_type} model...")
    
    # Perform ABSA
    absa_results = absa_model.batch_analyze_reviews(unique_reviews)
    print(f"✅ Generated {len(absa_results)} ABSA predictions")
    
    # Save ABSA results
    absa_results.to_csv('absa_results.csv', index=False)
    print("💾 Saved ABSA results to 'absa_results.csv'")
    
    # Step 5: Generate Summary Statistics
    print("\n📊 Step 3: Analysis Summary")
    
    print(f"Total Reviews Analyzed: {absa_results['review_id'].nunique()}")
    print(f"Total Aspects Identified: {len(absa_results)}")
    print(f"Unique Aspects: {absa_results['aspect'].nunique()}")
    
    print("\nAspect Distribution:")
    aspect_counts = absa_results['aspect'].value_counts()
    for aspect, count in aspect_counts.head().items():
        print(f"  {aspect}: {count}")
    
    print("\nSentiment Distribution:")
    sentiment_counts = absa_results['predicted_sentiment'].value_counts()
    for sentiment, count in sentiment_counts.items():
        print(f"  {sentiment}: {count} ({count/len(absa_results)*100:.1f}%)")
    
    if 'confidence' in absa_results.columns:
        avg_confidence = absa_results['confidence'].mean()
        print(f"\nAverage Confidence: {avg_confidence:.3f}")
    
    print("\n🎉 ABSA Analysis Complete!")
    print("📁 Generated Files:")
    print("  - processed_reviews.csv (preprocessed data)")
    print("  - absa_results.csv (ABSA predictions)")
    print("\n🚀 Next Step: Run 'streamlit run absa_dashboard.py' to view the dashboard!")

if __name__ == "__main__":
    main()