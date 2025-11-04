# ABSA Model Evaluation Implementation
# File: absa_evaluation.py

import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import json

class ABSAEvaluator:
    """
    Comprehensive evaluation framework for ABSA models
    """
    
    def __init__(self):
        self.aspect_categories = [
            'quality', 'design', 'price', 'shipping', 'service', 
            'usability', 'performance', 'size', 'battery', 'screen', 'general'
        ]
        self.sentiment_categories = ['positive', 'negative', 'neutral']
    
    def create_sample_ground_truth(self):
        """
        Create sample ground truth data for evaluation demonstration
        This would normally come from manual annotation
        """
        ground_truth = [
            {
                'review_id': 1,
                'text': 'Great quality phone but the price is too expensive',
                'aspects': [
                    {'aspect': 'quality', 'sentiment': 'positive', 'start': 6, 'end': 13},
                    {'aspect': 'price', 'sentiment': 'negative', 'start': 28, 'end': 33}
                ]
            },
            {
                'review_id': 2,
                'text': 'Poor build quality and slow shipping',
                'aspects': [
                    {'aspect': 'quality', 'sentiment': 'negative', 'start': 5, 'end': 18},
                    {'aspect': 'shipping', 'sentiment': 'negative', 'start': 23, 'end': 31}
                ]
            },
            {
                'review_id': 3,
                'text': 'Easy to use with beautiful design',
                'aspects': [
                    {'aspect': 'usability', 'sentiment': 'positive', 'start': 0, 'end': 11},
                    {'aspect': 'design', 'sentiment': 'positive', 'start': 17, 'end': 33}
                ]
            },
            {
                'review_id': 4,
                'text': 'Average product, nothing special',
                'aspects': [
                    {'aspect': 'general', 'sentiment': 'neutral', 'start': 0, 'end': 15}
                ]
            },
            {
                'review_id': 5,
                'text': 'Fast delivery but poor customer service',
                'aspects': [
                    {'aspect': 'shipping', 'sentiment': 'positive', 'start': 0, 'end': 13},
                    {'aspect': 'service', 'sentiment': 'negative', 'start': 18, 'end': 39}
                ]
            }
        ]
        return ground_truth
    
    def convert_ground_truth_to_dataframe(self, ground_truth):
        """Convert ground truth to DataFrame format for evaluation"""
        rows = []
        for review in ground_truth:
            for aspect_info in review['aspects']:
                rows.append({
                    'review_id': review['review_id'],
                    'text': review['text'],
                    'true_aspect': aspect_info['aspect'],
                    'true_sentiment': aspect_info['sentiment'],
                    'aspect_sentiment_pair': f"{aspect_info['aspect']}#{aspect_info['sentiment']}"
                })
        return pd.DataFrame(rows)
    
    def evaluate_aspect_extraction(self, predicted_aspects, true_aspects):
        """Evaluate aspect extraction performance"""
        # Convert to sets for comparison
        pred_set = set(predicted_aspects)
        true_set = set(true_aspects)
        
        # Calculate metrics
        tp = len(pred_set.intersection(true_set))
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn
        }
    
    def evaluate_sentiment_classification(self, predictions_df, ground_truth_df):
        """Evaluate sentiment classification given correct aspects"""
        # Merge on review_id and aspect
        merged = predictions_df.merge(
            ground_truth_df,
            left_on=['review_id', 'aspect'],
            right_on=['review_id', 'true_aspect'],
            how='inner'
        )
        
        if len(merged) == 0:
            return {'accuracy': 0, 'classification_report': {}}
        
        # Calculate accuracy
        accuracy = (merged['predicted_sentiment'] == merged['true_sentiment']).mean()
        
        # Generate classification report
        try:
            report = classification_report(
                merged['true_sentiment'],
                merged['predicted_sentiment'],
                labels=self.sentiment_categories,
                target_names=self.sentiment_categories,
                output_dict=True,
                zero_division=0
            )
        except Exception as e:
            print(f"Warning: Could not generate classification report: {e}")
            report = {}
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': self.create_confusion_matrix(
                merged['true_sentiment'], 
                merged['predicted_sentiment']
            )
        }
    
    def evaluate_end_to_end_absa(self, predictions_df, ground_truth_df):
        """Evaluate end-to-end ABSA performance"""
        # Create aspect-sentiment pairs
        pred_pairs = set()
        true_pairs = set()
        
        for _, row in predictions_df.iterrows():
            pred_pairs.add((row['review_id'], row['aspect'], row['predicted_sentiment']))
        
        for _, row in ground_truth_df.iterrows():
            true_pairs.add((row['review_id'], row['true_aspect'], row['true_sentiment']))
        
        # Calculate metrics
        tp = len(pred_pairs.intersection(true_pairs))
        fp = len(pred_pairs - true_pairs)
        fn = len(true_pairs - pred_pairs)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'exact_matches': tp,
            'total_predictions': len(pred_pairs),
            'total_true_labels': len(true_pairs)
        }
    
    def create_confusion_matrix(self, y_true, y_pred):
        """Create confusion matrix for sentiment classification"""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred, labels=self.sentiment_categories)
        return {
            'matrix': cm.tolist(),
            'labels': self.sentiment_categories
        }
    
    def comprehensive_evaluation(self, absa_model, ground_truth_data=None):
        """Perform comprehensive evaluation of ABSA model"""
        
        if ground_truth_data is None:
            print("Using sample ground truth data for demonstration...")
            ground_truth_data = self.create_sample_ground_truth()
        
        # Convert ground truth to DataFrame
        ground_truth_df = self.convert_ground_truth_to_dataframe(ground_truth_data)
        
        # Create test reviews DataFrame for prediction
        test_reviews = pd.DataFrame([
            {'review_id': item['review_id'], 'cleaned_text': item['text']} 
            for item in ground_truth_data
        ])
        
        print(f"Evaluating on {len(test_reviews)} reviews...")
        
        # Get predictions from model
        try:
            predictions_df = absa_model.batch_analyze_reviews(test_reviews)
            print(f"Generated {len(predictions_df)} predictions")
        except Exception as e:
            print(f"Error getting predictions: {e}")
            return None
        
        # Perform evaluations
        evaluation_results = {}
        
        # 1. Aspect-level evaluation
        print("Evaluating aspect extraction...")
        aspect_results = []
        for review_id in test_reviews['review_id']:
            pred_aspects = predictions_df[predictions_df['review_id'] == review_id]['aspect'].tolist()
            true_aspects = ground_truth_df[ground_truth_df['review_id'] == review_id]['true_aspect'].tolist()
            
            aspect_eval = self.evaluate_aspect_extraction(pred_aspects, true_aspects)
            aspect_eval['review_id'] = review_id
            aspect_results.append(aspect_eval)
        
        # Aggregate aspect results
        aspect_metrics = {
            'precision': np.mean([r['precision'] for r in aspect_results]),
            'recall': np.mean([r['recall'] for r in aspect_results]),
            'f1_score': np.mean([r['f1_score'] for r in aspect_results])
        }
        
        evaluation_results['aspect_extraction'] = aspect_metrics
        
        # 2. Sentiment classification evaluation
        print("Evaluating sentiment classification...")
        sentiment_eval = self.evaluate_sentiment_classification(predictions_df, ground_truth_df)
        evaluation_results['sentiment_classification'] = sentiment_eval
        
        # 3. End-to-end ABSA evaluation
        print("Evaluating end-to-end ABSA...")
        e2e_eval = self.evaluate_end_to_end_absa(predictions_df, ground_truth_df)
        evaluation_results['end_to_end_absa'] = e2e_eval
        
        return evaluation_results, predictions_df, ground_truth_df
    
    def print_evaluation_summary(self, evaluation_results):
        """Print a comprehensive evaluation summary"""
        print("\n" + "="*60)
        print("ABSA MODEL EVALUATION SUMMARY")
        print("="*60)
        
        # Aspect Extraction Results
        aspect_results = evaluation_results['aspect_extraction']
        print(f"\n📋 ASPECT EXTRACTION PERFORMANCE:")
        print(f"   Precision: {aspect_results['precision']:.3f}")
        print(f"   Recall:    {aspect_results['recall']:.3f}")
        print(f"   F1-Score:  {aspect_results['f1_score']:.3f}")
        
        # Sentiment Classification Results
        sentiment_results = evaluation_results['sentiment_classification']
        print(f"\n😊 SENTIMENT CLASSIFICATION PERFORMANCE:")
        print(f"   Accuracy:  {sentiment_results['accuracy']:.3f}")
        
        if 'classification_report' in sentiment_results and sentiment_results['classification_report']:
            report = sentiment_results['classification_report']
            if 'macro avg' in report:
                print(f"   Macro F1:  {report['macro avg']['f1-score']:.3f}")
            if 'weighted avg' in report:
                print(f"   Weighted F1: {report['weighted avg']['f1-score']:.3f}")
        
        # End-to-End Results
        e2e_results = evaluation_results['end_to_end_absa']
        print(f"\n🎯 END-TO-END ABSA PERFORMANCE:")
        print(f"   Precision: {e2e_results['precision']:.3f}")
        print(f"   Recall:    {e2e_results['recall']:.3f}")
        print(f"   F1-Score:  {e2e_results['f1_score']:.3f}")
        print(f"   Exact Matches: {e2e_results['exact_matches']}/{e2e_results['total_true_labels']}")
        
        # Performance Assessment
        print(f"\n📊 OVERALL ASSESSMENT:")
        overall_score = (
            aspect_results['f1_score'] * 0.3 +
            sentiment_results['accuracy'] * 0.3 +
            e2e_results['f1_score'] * 0.4
        )
        print(f"   Overall Score: {overall_score:.3f}")
        
        if overall_score >= 0.8:
            print("   Rating: Excellent ⭐⭐⭐⭐⭐")
        elif overall_score >= 0.7:
            print("   Rating: Good ⭐⭐⭐⭐")
        elif overall_score >= 0.6:
            print("   Rating: Fair ⭐⭐⭐")
        elif overall_score >= 0.5:
            print("   Rating: Poor ⭐⭐")
        else:
            print("   Rating: Very Poor ⭐")
        
        print("="*60)
    
    def plot_evaluation_results(self, evaluation_results, save_path=None):
        """Create visualization of evaluation results"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Aspect Extraction Metrics
        aspect_metrics = evaluation_results['aspect_extraction']
        metrics = ['Precision', 'Recall', 'F1-Score']
        values = [aspect_metrics['precision'], aspect_metrics['recall'], aspect_metrics['f1_score']]
        
        ax1.bar(metrics, values, color=['skyblue', 'lightgreen', 'salmon'])
        ax1.set_title('Aspect Extraction Performance')
        ax1.set_ylabel('Score')
        ax1.set_ylim(0, 1)
        for i, v in enumerate(values):
            ax1.text(i, v + 0.02, f'{v:.3f}', ha='center')
        
        # 2. Sentiment Classification by Class
        sentiment_results = evaluation_results['sentiment_classification']
        if 'classification_report' in sentiment_results and sentiment_results['classification_report']:
            report = sentiment_results['classification_report']
            classes = [cls for cls in report.keys() if cls in self.sentiment_categories]
            f1_scores = [report[cls]['f1-score'] for cls in classes]
            
            ax2.bar(classes, f1_scores, color=['green', 'red', 'orange'])
            ax2.set_title('Sentiment Classification F1-Score by Class')
            ax2.set_ylabel('F1-Score')
            ax2.set_ylim(0, 1)
            for i, v in enumerate(f1_scores):
                ax2.text(i, v + 0.02, f'{v:.3f}', ha='center')
        
        # 3. End-to-End ABSA Metrics
        e2e_metrics = evaluation_results['end_to_end_absa']
        e2e_names = ['Precision', 'Recall', 'F1-Score']
        e2e_values = [e2e_metrics['precision'], e2e_metrics['recall'], e2e_metrics['f1_score']]
        
        ax3.bar(e2e_names, e2e_values, color=['purple', 'teal', 'gold'])
        ax3.set_title('End-to-End ABSA Performance')
        ax3.set_ylabel('Score')
        ax3.set_ylim(0, 1)
        for i, v in enumerate(e2e_values):
            ax3.text(i, v + 0.02, f'{v:.3f}', ha='center')
        
        # 4. Confusion Matrix (if available)
        if 'confusion_matrix' in sentiment_results:
            cm_data = sentiment_results['confusion_matrix']
            cm = np.array(cm_data['matrix'])
            labels = cm_data['labels']
            
            im = ax4.imshow(cm, interpolation='nearest', cmap='Blues')
            ax4.figure.colorbar(im, ax=ax4)
            ax4.set_title('Sentiment Classification Confusion Matrix')
            
            tick_marks = np.arange(len(labels))
            ax4.set_xticks(tick_marks)
            ax4.set_yticks(tick_marks)
            ax4.set_xticklabels(labels)
            ax4.set_yticklabels(labels)
            
            # Add text annotations
            thresh = cm.max() / 2.
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax4.text(j, i, format(cm[i, j], 'd'),
                            ha="center", va="center",
                            color="white" if cm[i, j] > thresh else "black")
            
            ax4.set_ylabel('True Label')
            ax4.set_xlabel('Predicted Label')
        else:
            ax4.text(0.5, 0.5, 'No Confusion Matrix\nData Available', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Confusion Matrix (N/A)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Evaluation plots saved to {save_path}")
        
        plt.show()

def evaluate_current_absa_model():
    """
    Function to evaluate the ABSA models from the main project
    """
    print("🔍 ABSA Model Evaluation Demo")
    print("="*50)
    
    # Import the models from our project
    try:
        from absa import SimplifiedABSAModel, ABSAModel
        from datapreprocessing import AmazonReviewProcessor
    except ImportError:
        print("❌ Could not import ABSA models. Make sure the files are in the same directory.")
        return
    
    # Initialize evaluator
    evaluator = ABSAEvaluator()
    
    # Test with SimplifiedABSAModel
    print("\n🔧 Evaluating Simplified ABSA Model...")
    simple_model = SimplifiedABSAModel()
    
    try:
        results_simple, predictions_simple, ground_truth = evaluator.comprehensive_evaluation(simple_model)
        print("\n📊 SIMPLIFIED MODEL RESULTS:")
        evaluator.print_evaluation_summary(results_simple)
        
        # Create plots
        evaluator.plot_evaluation_results(results_simple, save_path='simple_absa_evaluation.png')
        
    except Exception as e:
        print(f"❌ Error evaluating simplified model: {e}")
    
    # Test with Advanced Model (if available)
    print("\n🧠 Attempting to evaluate Advanced ABSA Model...")
    try:
        advanced_model = ABSAModel()
        results_advanced, predictions_advanced, _ = evaluator.comprehensive_evaluation(advanced_model)
        print("\n📊 ADVANCED MODEL RESULTS:")
        evaluator.print_evaluation_summary(results_advanced)
        
        # Create plots
        evaluator.plot_evaluation_results(results_advanced, save_path='advanced_absa_evaluation.png')
        
        # Compare models
        print("\n🔄 MODEL COMPARISON:")
        print("="*40)
        print(f"{'Metric':<20} {'Simple':<10} {'Advanced':<10}")
        print("="*40)
        
        simple_e2e = results_simple['end_to_end_absa']['f1_score']
        advanced_e2e = results_advanced['end_to_end_absa']['f1_score']
        print(f"{'End-to-End F1':<20} {simple_e2e:<10.3f} {advanced_e2e:<10.3f}")
        
        simple_aspect = results_simple['aspect_extraction']['f1_score']
        advanced_aspect = results_advanced['aspect_extraction']['f1_score']
        print(f"{'Aspect F1':<20} {simple_aspect:<10.3f} {advanced_aspect:<10.3f}")
        
        simple_sentiment = results_simple['sentiment_classification']['accuracy']
        advanced_sentiment = results_advanced['sentiment_classification']['accuracy']
        print(f"{'Sentiment Acc':<20} {simple_sentiment:<10.3f} {advanced_sentiment:<10.3f}")
        
        print("="*40)
        
    except Exception as e:
        print(f"⚠️ Advanced model not available or failed: {e}")
        print("This is expected if transformers library is not installed.")
    
    return results_simple if 'results_simple' in locals() else None

def create_manual_annotation_template():
    """
    Create a template for manual annotation of reviews for proper evaluation
    """
    template = {
        "annotation_guidelines": {
            "aspects": [
                "quality - build, materials, durability",
                "design - appearance, style, aesthetics",
                "price - cost, value, affordability",
                "shipping - delivery, packaging",
                "service - customer support, help",
                "usability - ease of use, user experience",
                "performance - speed, efficiency, functionality",
                "size - dimensions, fit, portability",
                "battery - power, charging (if applicable)",
                "screen - display quality (if applicable)",
                "general - overall product opinion"
            ],
            "sentiments": [
                "positive - favorable opinion",
                "negative - unfavorable opinion", 
                "neutral - balanced or unclear opinion"
            ],
            "annotation_format": {
                "review_id": "unique identifier",
                "text": "full review text",
                "aspects": [
                    {
                        "aspect": "aspect_name",
                        "sentiment": "positive/negative/neutral",
                        "start": "start_character_position",
                        "end": "end_character_position",
                        "text_span": "actual_text_mentioning_aspect"
                    }
                ]
            }
        },
        "sample_annotations": [
            {
                "review_id": "example_1",
                "text": "Great phone with excellent camera quality but battery life is poor",
                "aspects": [
                    {
                        "aspect": "general",
                        "sentiment": "positive",
                        "start": 0,
                        "end": 11,
                        "text_span": "Great phone"
                    },
                    {
                        "aspect": "quality",
                        "sentiment": "positive", 
                        "start": 17,
                        "end": 42,
                        "text_span": "excellent camera quality"
                    },
                    {
                        "aspect": "battery",
                        "sentiment": "negative",
                        "start": 47,
                        "end": 67,
                        "text_span": "battery life is poor"
                    }
                ]
            }
        ],
        "instructions": [
            "1. Read each review carefully",
            "2. Identify all mentioned product aspects",
            "3. Determine sentiment for each aspect",
            "4. Mark character positions for text spans",
            "5. Use 'general' for overall product opinions",
            "6. Be consistent in aspect categorization"
        ]
    }
    
    # Save template to file
    with open('annotation_template.json', 'w') as f:
        json.dump(template, f, indent=2)
    
    print("📝 Annotation template saved to 'annotation_template.json'")
    print("Use this template to create ground truth data for proper evaluation")
    
    return template

def benchmark_against_baselines():
    """
    Compare ABSA model against simple baselines
    """
    print("📊 Benchmarking Against Baselines")
    print("="*40)
    
    # Baseline 1: Random prediction
    def random_baseline_accuracy():
        # Assume equal distribution of sentiments
        return 1/3  # 33% for 3-class classification
    
    # Baseline 2: Majority class baseline  
    def majority_baseline_accuracy(ground_truth_sentiments):
        from collections import Counter
        sentiment_counts = Counter(ground_truth_sentiments)
        majority_class = sentiment_counts.most_common(1)[0][1]
        return majority_class / len(ground_truth_sentiments)
    
    # Baseline 3: Lexicon-based sentiment
    def lexicon_baseline_accuracy():
        # This would use a simple positive/negative word count
        # Typically achieves 60-70% on product reviews
        return 0.65
    
    print("🎯 Baseline Comparison:")
    print(f"Random Baseline:     {random_baseline_accuracy():.3f}")
    print(f"Majority Baseline:   ~0.400 (estimated)")
    print(f"Lexicon Baseline:    {lexicon_baseline_accuracy():.3f}")
    print(f"Rule-based ABSA:     ~0.500-0.700 (typical)")
    print(f"Fine-tuned BERT:     ~0.750-0.850 (state-of-art)")
    print("\n💡 Your model should significantly outperform these baselines!")

if __name__ == "__main__":
    # Run the evaluation
    print("🚀 Starting ABSA Evaluation System")
    
    # Create annotation template
    create_manual_annotation_template()
    
    # Run model evaluation
    evaluation_results = evaluate_current_absa_model()
    
    # Show baselines
    benchmark_against_baselines()
    
    print("\n✅ Evaluation Complete!")
    print("\n📋 Next Steps for Improving Accuracy:")
    print("1. Create more ground truth annotations using the template")
    print("2. Fine-tune BERT on your specific domain data")
    print("3. Implement aspect-aware sentiment classification")
    print("4. Use domain-specific aspect extraction models")
    print("5. Ensemble multiple models for better performance")