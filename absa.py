# ABSA model implementation
# File: absa.py

import pandas as pd
import numpy as np
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Try to import transformers, but provide fallback
try:
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModel, AutoConfig
    from transformers import pipeline, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers not available. Using simplified model only.")

class ABSAModel:
    """
    Advanced Aspect-Based Sentiment Analysis Model using BERT/RoBERTa
    """
    def __init__(self, model_name="distilbert-base-uncased-finetuned-sst-2-english"):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library not available")
            
        self.model_name = model_name
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        try:
            # Initialize sentiment analysis pipeline
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=model_name,
                return_all_scores=True,
                device=0 if torch.cuda.is_available() else -1
            )
            print("✅ Advanced ABSA model loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load advanced model: {e}")
            raise e
        
        # Aspect extraction patterns
        self.aspect_patterns = {
            'quality': ['quality', 'build', 'material', 'construction', 'durability', 'solid', 'sturdy'],
            'design': ['design', 'look', 'appearance', 'style', 'color', 'beautiful', 'attractive'],
            'price': ['price', 'cost', 'expensive', 'cheap', 'affordable', 'value', 'money', 'worth'],
            'shipping': ['shipping', 'delivery', 'arrived', 'fast', 'slow', 'packaging'],
            'service': ['service', 'customer', 'support', 'help', 'staff'],
            'usability': ['easy', 'difficult', 'simple', 'user', 'intuitive'],
            'performance': ['performance', 'speed', 'works', 'function', 'reliable'],
            'size': ['size', 'big', 'small', 'large', 'compact', 'fit']
        }
        
    def extract_aspects_advanced(self, text):
        """Extract aspects using keyword matching with context"""
        text_lower = text.lower()
        aspects_found = []
        
        for aspect, keywords in self.aspect_patterns.items():
            for keyword in keywords:
                if keyword in text_lower:
                    aspects_found.append(aspect)
                    break
                    
        return aspects_found if aspects_found else ['general']
    
    def analyze_aspect_sentiment(self, text, aspect):
        """Analyze sentiment for a specific aspect in the text"""
        try:
            # Create aspect-focused input
            aspect_text = f"Regarding {aspect}: {text}"
            
            # Get sentiment scores
            results = self.sentiment_pipeline(aspect_text)
            
            # Process results
            sentiment_scores = {}
            labels = {r['label'].lower(): r['score'] for r in results[0]}
            # Normalize label space across models (2-class and 3-class)
            pos = labels.get('positive', labels.get('label_2', 0.0))
            neg = labels.get('negative', labels.get('label_0', 0.0))
            neu = labels.get('neutral', labels.get('label_1', None))

            if neu is None:
                # Synthesize a neutral confidence for 2-class models
                # Lower max(pos, neg) implies more neutrality
                neu = max(0.0, 1.0 - max(pos, neg)) * 0.8

            sentiment_scores = {
                'positive': float(pos),
                'negative': float(neg),
                'neutral': float(neu)
            }
            
            # Determine final sentiment
            max_sentiment = max(sentiment_scores.items(), key=lambda x: x[1])
            
            return {
                'sentiment': max_sentiment[0],
                'confidence': max_sentiment[1],
                'scores': sentiment_scores
            }
        except Exception as e:
            print(f"Error in sentiment analysis: {e}")
            return {
                'sentiment': 'neutral',
                'confidence': 0.5,
                'scores': {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}
            }
    
    def analyze_review(self, review_text):
        """Perform complete ABSA on a review"""
        aspects = self.extract_aspects_advanced(review_text)
        
        results = []
        for aspect in aspects:
            sentiment_analysis = self.analyze_aspect_sentiment(review_text, aspect)
            
            results.append({
                'aspect': aspect,
                'sentiment': sentiment_analysis['sentiment'],
                'confidence': sentiment_analysis['confidence'],
                'sentiment_scores': sentiment_analysis['scores']
            })
        
        return results
    
    def batch_analyze_reviews(self, reviews_df, text_column='cleaned_text'):
        """Analyze multiple reviews"""
        all_results = []
        
        for idx, row in reviews_df.iterrows():
            if idx % 100 == 0:
                print(f"Processed {idx}/{len(reviews_df)} reviews")
                
            text = row[text_column]
            review_id = row.get('review_id', idx)
            
            # Analyze the review
            absa_results = self.analyze_review(text)
            
            for result in absa_results:
                all_results.append({
                    'review_id': review_id,
                    'original_text': text,
                    'aspect': result['aspect'],
                    'predicted_sentiment': result['sentiment'],
                    'confidence': result['confidence'],
                    'positive_score': result['sentiment_scores'].get('positive', 0),
                    'negative_score': result['sentiment_scores'].get('negative', 0),
                    'neutral_score': result['sentiment_scores'].get('neutral', 0)
                })
        
        return pd.DataFrame(all_results)

class SimplifiedABSAModel:
    """
    Simplified ABSA model using rule-based approach
    """
    def __init__(self):
        self.aspect_keywords = {
            'quality': ['quality', 'build', 'material', 'construction', 'durability', 'solid', 'sturdy', 'cheap', 'flimsy'],
            'design': ['design', 'look', 'appearance', 'style', 'color', 'beautiful', 'ugly', 'attractive', 'pretty'],
            'price': ['price', 'cost', 'expensive', 'cheap', 'affordable', 'value', 'money', 'worth', 'budget'],
            'shipping': ['shipping', 'delivery', 'arrived', 'fast', 'slow', 'packaging', 'package'],
            'service': ['service', 'customer', 'support', 'help', 'staff', 'response', 'friendly', 'rude'],
            'usability': ['easy', 'difficult', 'simple', 'complex', 'user-friendly', 'intuitive', 'confusing'],
            'performance': ['performance', 'speed', 'fast', 'slow', 'efficient', 'works', 'function', 'reliable'],
            'size': ['size', 'big', 'small', 'large', 'tiny', 'compact', 'huge', 'fit'],
            'battery': ['battery', 'charge', 'charging', 'power', 'life', 'drain'],
            'screen': ['screen', 'display', 'brightness', 'clear', 'blurry']
        }
        
        self.positive_words = [
            'good', 'great', 'excellent', 'amazing', 'love', 'best', 'perfect', 'wonderful',
            'awesome', 'fantastic', 'outstanding', 'superb', 'brilliant', 'impressive',
            'satisfied', 'happy', 'pleased', 'recommend', 'useful', 'helpful', 'nice',
            'beautiful', 'fast', 'easy', 'comfortable', 'reliable', 'durable', 'solid'
        ]
        
        self.negative_words = [
            'bad', 'poor', 'terrible', 'awful', 'hate', 'worst', 'horrible', 'slow',
            'difficult', 'hard', 'confusing', 'disappointed', 'frustrating', 'annoying',
            'useless', 'worthless', 'broken', 'defective', 'cheap', 'flimsy', 'ugly',
            'uncomfortable', 'unreliable', 'waste', 'regret', 'return', 'refund'
        ]
        
        print("✅ Simplified ABSA model initialized")
    
    def extract_aspects(self, text):
        """Extract aspects from text using keyword matching"""
        text_lower = text.lower()
        found_aspects = []
        
        for aspect, keywords in self.aspect_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    found_aspects.append(aspect)
                    break
                    
        return found_aspects if found_aspects else ['general']
    
    def predict_sentiment(self, text):
        """Predict sentiment using rule-based approach"""
        text_lower = text.lower()
        
        # Count positive and negative words
        pos_count = sum(1 for word in self.positive_words if word in text_lower)
        neg_count = sum(1 for word in self.negative_words if word in text_lower)
        
        # Calculate confidence based on word counts
        total_sentiment_words = pos_count + neg_count
        
        if total_sentiment_words == 0:
            return 'neutral', 0.5
        
        if pos_count > neg_count:
            confidence = min(0.9, 0.6 + (pos_count - neg_count) * 0.1)
            return 'positive', confidence
        elif neg_count > pos_count:
            confidence = min(0.9, 0.6 + (neg_count - pos_count) * 0.1)
            return 'negative', confidence
        else:
            return 'neutral', 0.6
    
    def batch_analyze_reviews(self, reviews_df, text_column='cleaned_text'):
        """Analyze multiple reviews"""
        results = []
        
        for idx, row in reviews_df.iterrows():
            if idx % 100 == 0:
                print(f"Processed {idx}/{len(reviews_df)} reviews")
                
            text = row[text_column]
            review_id = row.get('review_id', idx)
            
            # Extract aspects
            aspects = self.extract_aspects(text)
            
            # Analyze sentiment for each aspect
            for aspect in aspects:
                sentiment, confidence = self.predict_sentiment(text)
                
                results.append({
                    'review_id': review_id,
                    'original_text': text,
                    'aspect': aspect,
                    'predicted_sentiment': sentiment,
                    'confidence': confidence
                })
        
        print(f"✅ Analysis complete: {len(results)} predictions generated")
        return pd.DataFrame(results)

# Test function
def test_absa_models():
    """Test both ABSA models"""
    print("Testing ABSA Models...")
    
    # Sample data
    sample_reviews = pd.DataFrame({
        'review_id': [1, 2, 3],
        'cleaned_text': [
            'great product with excellent quality and fast shipping',
            'poor design and expensive price, very disappointed',
            'good value for money, easy to use'
        ]
    })
    
    # Test simplified model
    print("\n🔧 Testing Simplified Model:")
    simple_model = SimplifiedABSAModel()
    simple_results = simple_model.batch_analyze_reviews(sample_reviews)
    print(simple_results)
    
    # Test advanced model if available
    if TRANSFORMERS_AVAILABLE:
        try:
            print("\n🧠 Testing Advanced Model:")
            advanced_model = ABSAModel()
            advanced_results = advanced_model.batch_analyze_reviews(sample_reviews)
            print(advanced_results)
        except Exception as e:
            print(f"Advanced model test failed: {e}")
    
    return simple_results

if __name__ == "__main__":
    test_absa_models()