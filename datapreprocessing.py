# Data preprocessing module for Amazon reviews
# File: datapreprocessing.py

import pandas as pd
import numpy as np
import re
import nltk
from collections import defaultdict, Counter
import json
import warnings
warnings.filterwarnings('ignore')

class AmazonReviewProcessor:
    """
    Class for preprocessing Amazon reviews dataset for ABSA
    """
    def __init__(self):
        # Download NLTK data if needed
        try:
            import nltk
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            try:
                nltk.download('punkt')
            except:
                print("Could not download NLTK punkt tokenizer")
            
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            try:
                nltk.download('stopwords')
            except:
                print("Could not download NLTK stopwords")
            
        # Common aspect categories for Amazon products
        self.aspect_keywords = {
            'quality': ['quality', 'build', 'material', 'construction', 'durability', 'sturdy', 'cheap', 'flimsy', 'solid', 'strong'],
            'design': ['design', 'look', 'appearance', 'style', 'color', 'beautiful', 'ugly', 'attractive', 'pretty', 'nice'],
            'price': ['price', 'cost', 'expensive', 'cheap', 'affordable', 'value', 'money', 'worth', 'budget', 'deal'],
            'shipping': ['shipping', 'delivery', 'arrived', 'fast', 'slow', 'packaging', 'package', 'box', 'wrapped'],
            'service': ['service', 'customer', 'support', 'help', 'staff', 'response', 'friendly', 'rude', 'helpful'],
            'usability': ['easy', 'difficult', 'simple', 'complex', 'user-friendly', 'intuitive', 'confusing', 'convenient'],
            'performance': ['performance', 'speed', 'fast', 'slow', 'efficient', 'works', 'function', 'reliable', 'stable'],
            'size': ['size', 'big', 'small', 'large', 'tiny', 'compact', 'huge', 'fit', 'fits', 'dimensions'],
            'battery': ['battery', 'charge', 'charging', 'power', 'lasted', 'drain', 'life', 'plug'],
            'screen': ['screen', 'display', 'brightness', 'clear', 'blurry', 'resolution', 'pixels']
        }
        
    def clean_text(self, text):
        """Clean and preprocess text"""
        if pd.isna(text):
            return ""
        
        # Convert to string if not already
        text = str(text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep periods, commas, and exclamation marks
        text = re.sub(r'[^\w\s.,!?\'-]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Convert to lowercase
        text = text.lower()
        
        return text
    
    def extract_aspects_simple(self, text):
        """Simple aspect extraction based on keyword matching"""
        text = text.lower()
        found_aspects = []
        
        for aspect, keywords in self.aspect_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    found_aspects.append(aspect)
                    break
                    
        return found_aspects if found_aspects else ['general']
    
    def determine_sentiment_from_rating(self, rating):
        """Convert rating to sentiment"""
        try:
            rating = float(rating)
            if rating >= 4:
                return 'positive'
            elif rating <= 2:
                return 'negative'
            else:
                return 'neutral'
        except (ValueError, TypeError):
            return 'neutral'
    
    def process_reviews_dataset(self, df, text_column='reviewText', rating_column='overall', max_samples=None):
        """
        Process Amazon reviews dataset
        """
        print(f"Processing dataset with columns: {list(df.columns)}")
        print(f"Using text column: {text_column}")
        print(f"Using rating column: {rating_column}")
        
        # Take a sample if specified
        if max_samples and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=42)
            print(f"Sampled {len(df)} reviews for processing")
        
        processed_reviews = []
        
        for idx, row in df.iterrows():
            # Get text and rating with fallback handling
            review_text = row.get(text_column, '') if text_column else ''
            rating = row.get(rating_column, 3) if rating_column else 3
            
            # Skip if no text
            if pd.isna(review_text) or str(review_text).strip() == '':
                continue
            
            # Clean the text
            cleaned_text = self.clean_text(review_text)
            
            if len(cleaned_text.split()) < 3:  # Skip very short reviews
                continue
                
            # Extract aspects
            aspects = self.extract_aspects_simple(cleaned_text)
            
            # Determine sentiment based on rating
            sentiment = self.determine_sentiment_from_rating(rating)
            
            # Create record for each aspect
            for aspect in aspects:
                processed_reviews.append({
                    'review_id': idx,
                    'original_text': str(review_text)[:500],  # Limit length
                    'cleaned_text': cleaned_text[:500],  # Limit length
                    'aspect': aspect,
                    'sentiment': sentiment,
                    'rating': rating,
                    'aspect_sentiment_pair': f"{aspect}#{sentiment}"
                })
        
        result_df = pd.DataFrame(processed_reviews)
        print(f"Created {len(result_df)} aspect-sentiment pairs")
        return result_df

# Test function
def test_processor():
    """Test the processor with sample data"""
    print("Testing AmazonReviewProcessor...")
    
    # Create sample data
    sample_data = {
        'review': [
            "Great product! The quality is amazing and the price is very affordable.",
            "Poor design and expensive. The shipping was slow too.",
            "Good value for money. Easy to use and works well.",
            "The screen is clear but the battery life is terrible.",
            "Excellent customer service. Fast delivery and good packaging."
        ],
        'rating': [5, 2, 4, 3, 5]
    }
    
    sample_df = pd.DataFrame(sample_data)
    processor = AmazonReviewProcessor()
    
    processed = processor.process_reviews_dataset(
        sample_df, 
        text_column='review', 
        rating_column='rating'
    )
    
    print("Sample processed data:")
    print(processed.head(10))
    
    return processed

if __name__ == "__main__":
    test_processor()