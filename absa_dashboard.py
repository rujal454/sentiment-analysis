# Streamlit ABSA Dashboard
# File: absa_dashboard.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter
import io
from typing import List, Tuple, Dict
import hashlib
import time

# Pipeline imports
from datapreprocessing import AmazonReviewProcessor
from absa import ABSAModel, SimplifiedABSAModel

# Set page configuration
st.set_page_config(
    page_title="Product Reviews ABSA Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .stAlert {
        border-radius: 10px;
    }
    .custom-container {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load the processed ABSA data"""
    try:
        absa_results = pd.read_csv('absa_results.csv')
        processed_reviews = pd.read_csv('processed_reviews.csv')
        return absa_results, processed_reviews
    except FileNotFoundError as e:
        st.error(f"Data files not found: {e}")
        st.info("Please run the main ABSA analysis first by executing 'python main.py'")
        return None, None
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None

def create_sentiment_donut_chart(sentiment_data):
    """Create a beautiful donut chart for sentiment distribution"""
    colors = {
        'positive': '#28a745',  # Green
        'negative': '#dc3545',  # Red
        'neutral': '#ffc107'    # Yellow
    }

    fig = go.Figure(data=[go.Pie(
        labels=sentiment_data.index,
        values=sentiment_data.values,
        hole=0.4,
        marker=dict(
            colors=[colors.get(label, '#6c757d') for label in sentiment_data.index],
            line=dict(color='#ffffff', width=2)
        )
    )])

    fig.update_traces(
        textposition='inside', 
        textinfo='percent+label',
        textfont_size=12,
        textfont_color='white'
    )

    fig.update_layout(
        title={
            'text': "Overall Sentiment Distribution",
            'x': 0.5,
            'font': {'size': 18, 'color': '#2c3e50'}
        },
        height=400,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(t=80, b=20, l=20, r=20)
    )

    return fig

def create_aspect_sentiment_heatmap(absa_df):
    """Create heatmap showing sentiment distribution across aspects"""
    aspect_sentiment = absa_df.groupby(['aspect', 'predicted_sentiment']).size().unstack(fill_value=0)

    # Calculate percentages
    aspect_sentiment_pct = aspect_sentiment.div(aspect_sentiment.sum(axis=1), axis=0) * 100

    fig = px.imshow(
        aspect_sentiment_pct.values,
        x=aspect_sentiment_pct.columns,
        y=aspect_sentiment_pct.index,
        aspect="auto",
        color_continuous_scale="RdYlGn",
        title="Aspect-Sentiment Distribution (%)",
        text_auto=True
    )

    fig.update_xaxes(title="Sentiment")
    fig.update_yaxes(title="Aspect")
    fig.update_layout(
        height=500,
        title={'x': 0.5, 'font': {'size': 18, 'color': '#2c3e50'}}
    )

    return fig

def create_aspect_confidence_chart(absa_df):
    """Create bar chart showing average confidence by aspect"""
    confidence_by_aspect = absa_df.groupby('aspect')['confidence'].agg(['mean', 'count']).reset_index()
    confidence_by_aspect.columns = ['aspect', 'avg_confidence', 'count']

    fig = px.bar(
        confidence_by_aspect.sort_values('avg_confidence', ascending=True),
        x='avg_confidence',
        y='aspect',
        orientation='h',
        title="Average Prediction Confidence by Aspect",
        text='count',
        color='avg_confidence',
        color_continuous_scale='Viridis'
    )

    fig.update_traces(
        texttemplate='%{text} reviews', 
        textposition='outside',
        textfont_size=10
    )
    fig.update_xaxes(title="Average Confidence Score", range=[0, 1])
    fig.update_yaxes(title="Aspect")
    fig.update_layout(
        height=500,
        title={'x': 0.5, 'font': {'size': 18, 'color': '#2c3e50'}}
    )

    return fig

def create_wordcloud_matplotlib(text_data, title="Word Cloud"):
    """Generate word cloud using matplotlib"""
    try:
        from wordcloud import WordCloud
        
        if not text_data:
            return None

        # Combine all text
        all_text = ' '.join(str(text) for text in text_data if pd.notna(text))
        
        if not all_text.strip():
            return None

        # Create word cloud
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=100,
            colormap='viridis',
            relative_scaling=0.5,
            min_font_size=10
        ).generate(all_text)

        # Create matplotlib figure
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=16, color='#2c3e50', pad=20)

        return fig
    except ImportError:
        st.warning("WordCloud library not available. Install with: pip install wordcloud")
        return None

def create_sentiment_trend_chart(absa_df):
    """Create sentiment trend over review IDs"""
    sentiment_trend = absa_df.groupby('review_id')['predicted_sentiment'].apply(
        lambda x: x.value_counts().to_dict()
    ).reset_index()
    
    # Flatten the data
    trend_data = []
    for idx, row in sentiment_trend.iterrows():
        sentiments = row['predicted_sentiment']
        for sentiment, count in sentiments.items():
            trend_data.append({
                'review_id': row['review_id'],
                'sentiment': sentiment,
                'count': count
            })
    
    trend_df = pd.DataFrame(trend_data)
    
    if len(trend_df) > 0:
        fig = px.line(
            trend_df.groupby(['review_id', 'sentiment'])['count'].sum().reset_index(),
            x='review_id',
            y='count',
            color='sentiment',
            title="Sentiment Trend Across Reviews",
            color_discrete_map={
                'positive': '#28a745',
                'negative': '#dc3545',
                'neutral': '#ffc107'
            }
        )
        
        fig.update_layout(
            height=400,
            title={'x': 0.5, 'font': {'size': 18, 'color': '#2c3e50'}}
        )
        
        return fig
    return None

def main():
    # Header with custom styling
    st.markdown('<h1 class="main-header">🛍️ Product Reviews ABSA Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("### Aspect-Based Sentiment Analysis for Amazon Product Reviews")
    st.markdown("---")

    # =========================
    # Data upload & processing
    # =========================
    st.subheader("📥 Upload one or more CSV files")
    st.caption("Each CSV should contain a review text column and optionally a rating column")

    uploaded_files = st.file_uploader(
        "Upload CSV files",
        type=["csv"],
        accept_multiple_files=True,
        help="You can add multiple datasets; results will be combined with a dataset label"
    )

    def detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
        """Detect text and rating columns in a dataframe."""
        text_column = None
        rating_column = None

        text_candidates = ['reviewText', 'review_text', 'text', 'Review', 'comment', 'feedback', 'review', 'content', 'review_body', 'reviews']
        rating_candidates = ['overall', 'rating', 'score', 'Rating', 'stars']

        for col in text_candidates:
            if col in df.columns:
                text_column = col
                break

        for col in rating_candidates:
            if col in df.columns:
                rating_column = col
                break

        # Avoid URL-like columns for text detection
        def is_urlish(series: pd.Series) -> bool:
            sample = series.astype(str).head(50)
            url_ratio = (sample.str.contains(r"http[s]?://|www\.\S+", regex=True, case=False)).mean()
            return url_ratio > 0.3

        if text_column is None:
            candidates = [
                col for col in df.columns
                if df[col].dtype == 'object' and not col.lower().endswith('url') and not is_urlish(df[col])
            ]
            text_lengths = {col: df[col].astype(str).str.len().mean() for col in candidates}
            if text_lengths:
                text_column = max(text_lengths, key=text_lengths.get)

        if rating_column is None:
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    try:
                        if df[col].min() >= 1 and df[col].max() <= 5:
                            rating_column = col
                            break
                    except Exception:
                        pass

        return text_column, rating_column

    @st.cache_data(show_spinner=False)
    def process_and_analyze_single_csv(content: bytes, filename: str, content_hash: str, max_samples: int = 1000, model_choice: str = 'Fast', _nonce: float = 0.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Process one CSV content and run ABSA; returns (absa_results, processed_reviews)."""
        df = pd.read_csv(io.BytesIO(content))
        text_col, rating_col = detect_columns(df)

        processor = AmazonReviewProcessor()
        processed = processor.process_reviews_dataset(
            df,
            text_column=text_col,
            rating_column=rating_col,
            max_samples=max_samples
        )

        # Choose model with graceful fallback
        model: object
        if model_choice == 'Accurate':
            try:
                model = ABSAModel()
            except Exception:
                model = SimplifiedABSAModel()
        else:
            model = SimplifiedABSAModel()

        unique_reviews = processed[['review_id', 'cleaned_text']].drop_duplicates()
        absa_results = model.batch_analyze_reviews(unique_reviews)

        # Attach dataset label for multi-dataset analysis
        absa_results['dataset'] = filename
        processed['dataset'] = filename
        absa_results['dataset_hash'] = content_hash
        processed['dataset_hash'] = content_hash

        return absa_results, processed

    combined_absa = None
    combined_processed = None

    # Sidebar controls for processing speed and size
    st.sidebar.title("⚙️ Processing Options")
    model_choice = st.sidebar.radio(
        "Model",
        options=["Fast", "Accurate"],
        index=0,
        help="Fast uses a rule-based model. Accurate uses a transformer model (slower)."
    )
    max_upload_reviews = st.sidebar.slider(
        "Max reviews per dataset",
        min_value=100,
        max_value=3000,
        value=500,
        step=100,
        help="Limits how many reviews are processed from each uploaded CSV."
    )
    force_refresh = st.sidebar.button("🔄 Refresh analysis")
    refresh_nonce = time.time() if force_refresh else 0.0

    if uploaded_files and len(uploaded_files) > 0:
        with st.spinner('Processing uploaded dataset(s)...'):
            results: List[pd.DataFrame] = []
            processed_list: List[pd.DataFrame] = []
            for f in uploaded_files:
                try:
                    raw = f.getvalue()
                    content_hash = hashlib.md5(raw).hexdigest()
                    absa_df, proc_df = process_and_analyze_single_csv(
                        raw,
                        f.name,
                        content_hash,
                        max_samples=max_upload_reviews,
                        model_choice=model_choice,
                        _nonce=refresh_nonce
                    )
                    results.append(absa_df)
                    processed_list.append(proc_df)
                except Exception as e:
                    st.error(f"Failed to process {f.name}: {e}")

            if results:
                combined_absa = pd.concat(results, ignore_index=True)
                combined_processed = pd.concat(processed_list, ignore_index=True)
    else:
        # Fallback to precomputed CSVs if present
        with st.spinner('Loading data...'):
            absa_results, processed_reviews = load_data()
            combined_absa, combined_processed = absa_results, processed_reviews

    if combined_absa is None or combined_processed is None:
        st.stop()

    # Sidebar filters
    st.sidebar.title("🔍 Analysis Filters")
    st.sidebar.markdown("---")

    # Dataset selection when multiple uploaded
    if 'dataset' in combined_absa.columns and combined_absa['dataset'].nunique() > 1:
        datasets_available = ["All"] + sorted(combined_absa['dataset'].unique().tolist())
        selected_dataset = st.sidebar.selectbox("Dataset:", datasets_available, index=0)
        if selected_dataset != "All":
            absa_results = combined_absa[combined_absa['dataset'] == selected_dataset]
            processed_reviews = combined_processed[combined_processed['dataset'] == selected_dataset]
        else:
            absa_results = combined_absa
            processed_reviews = combined_processed
    else:
        absa_results = combined_absa
        processed_reviews = combined_processed

    # Clearly label uploaded results
    if uploaded_files and len(uploaded_files) > 0:
        st.markdown("---")
        st.markdown("### Results of Uploaded CSV")
        if 'dataset' in combined_absa.columns:
            uploaded_names = sorted(combined_absa['dataset'].unique().tolist())
            if len(uploaded_names) > 1:
                sel_name = st.selectbox("Select uploaded dataset:", uploaded_names)
                absa_results = combined_absa[combined_absa['dataset'] == sel_name]
                processed_reviews = combined_processed[combined_processed['dataset'] == sel_name]
                st.caption(f"Showing results for: {sel_name}")
            else:
                st.caption(f"Showing results for: {uploaded_names[0]}")

    # Data overview in sidebar
    st.sidebar.markdown("### 📊 Data Overview")
    st.sidebar.info(f"""
    - **Total Reviews**: {absa_results['review_id'].nunique():,}
    - **Total Predictions**: {len(absa_results):,}
    - **Unique Aspects**: {absa_results['aspect'].nunique()}
    """)

    # Aspect filter
    available_aspects = sorted(absa_results['aspect'].unique())
    selected_aspects = st.sidebar.multiselect(
        "Select Aspects:",
        available_aspects,
        default=available_aspects,
        help="Choose which product aspects to analyze"
    )

    # Sentiment filter
    available_sentiments = sorted(absa_results['predicted_sentiment'].unique())
    selected_sentiments = st.sidebar.multiselect(
        "Select Sentiments:",
        available_sentiments,
        default=available_sentiments,
        help="Filter by sentiment types"
    )

    # Confidence threshold
    if 'confidence' in absa_results.columns:
        min_confidence = st.sidebar.slider(
            "Minimum Confidence Threshold:",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
            help="Filter predictions by confidence score"
        )
    else:
        min_confidence = 0.0

    # Review count filter
    max_reviews = st.sidebar.slider(
        "Maximum Reviews to Analyze:",
        min_value=100,
        max_value=min(10000, len(absa_results)),
        value=min(1000, len(absa_results)),
        step=100,
        help="Limit analysis for better performance"
    )

    # Filter data based on selections
    filtered_absa = absa_results[
        (absa_results['aspect'].isin(selected_aspects)) &
        (absa_results['predicted_sentiment'].isin(selected_sentiments))
    ]
    
    if 'confidence' in filtered_absa.columns:
        filtered_absa = filtered_absa[filtered_absa['confidence'] >= min_confidence]
    
    # Limit to max reviews
    if len(filtered_absa) > max_reviews:
        filtered_absa = filtered_absa.head(max_reviews)

    # Main dashboard
    if len(filtered_absa) == 0:
        st.warning("⚠️ No data matches the selected filters. Please adjust your selections.")
        st.stop()

    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📝 Reviews</h3>
            <h2>{:,}</h2>
        </div>
        """.format(filtered_absa['review_id'].nunique()), unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Aspects</h3>
            <h2>{:,}</h2>
        </div>
        """.format(len(filtered_absa)), unsafe_allow_html=True)

    with col3:
        if 'confidence' in filtered_absa.columns:
            avg_confidence = filtered_absa['confidence'].mean()
            st.markdown("""
            <div class="metric-card">
                <h3>🎯 Confidence</h3>
                <h2>{:.2f}</h2>
            </div>
            """.format(avg_confidence), unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="metric-card">
                <h3>📊 Unique Aspects</h3>
                <h2>{}</h2>
            </div>
            """.format(filtered_absa['aspect'].nunique()), unsafe_allow_html=True)

    with col4:
        positive_ratio = (filtered_absa['predicted_sentiment'] == 'positive').mean()
        st.markdown("""
        <div class="metric-card">
            <h3>😊 Positive %</h3>
            <h2>{:.1f}%</h2>
        </div>
        """.format(positive_ratio*100), unsafe_allow_html=True)

    st.markdown("---")

    # Charts section
    st.subheader("📊 Sentiment Analysis Overview")

    # First row of charts
    col1, col2 = st.columns(2)

    with col1:
        # Sentiment distribution donut chart
        sentiment_counts = filtered_absa['predicted_sentiment'].value_counts()
        fig_donut = create_sentiment_donut_chart(sentiment_counts)
        st.plotly_chart(fig_donut, width='stretch')

    with col2:
        # Aspect frequency bar chart
        aspect_counts = filtered_absa['aspect'].value_counts()
        fig_aspects = px.bar(
            x=aspect_counts.values,
            y=aspect_counts.index,
            orientation='h',
            title="Aspect Frequency Distribution",
            labels={'x': 'Number of Reviews', 'y': 'Product Aspect'},
            color=aspect_counts.values,
            color_continuous_scale='Blues'
        )
        fig_aspects.update_layout(
            height=400,
            title={'x': 0.5, 'font': {'size': 18, 'color': '#2c3e50'}}
        )
        st.plotly_chart(fig_aspects, width='stretch')

    # Second row of charts
    col1, col2 = st.columns(2)

    with col1:
        # Aspect-sentiment heatmap
        if len(filtered_absa) > 0:
            fig_heatmap = create_aspect_sentiment_heatmap(filtered_absa)
            st.plotly_chart(fig_heatmap, width='stretch')

    with col2:
        # Confidence by aspect (if available)
        if 'confidence' in filtered_absa.columns:
            fig_confidence = create_aspect_confidence_chart(filtered_absa)
            st.plotly_chart(fig_confidence, width='stretch')
        else:
            # Alternative chart - sentiment distribution by aspect
            fig_alt = px.bar(
                filtered_absa.groupby(['aspect', 'predicted_sentiment']).size().reset_index(name='count'),
                x='aspect',
                y='count',
                color='predicted_sentiment',
                title="Sentiment Count by Aspect",
                color_discrete_map={
                    'positive': '#28a745',
                    'negative': '#dc3545',
                    'neutral': '#ffc107'
                }
            )
            fig_alt.update_layout(
                height=500,
                title={'x': 0.5, 'font': {'size': 18, 'color': '#2c3e50'}},
                xaxis_tickangle=-45
            )
            st.plotly_chart(fig_alt, width='stretch')

    # Word cloud section
    st.markdown("---")
    st.subheader("☁️ Word Cloud Analysis")

    wordcloud_col1, wordcloud_col2 = st.columns([1, 3])
    
    with wordcloud_col1:
        wordcloud_option = st.selectbox(
            "Select text source:",
            ["All Reviews", "Positive Reviews Only", "Negative Reviews Only", "Neutral Reviews Only"]
        )

    with wordcloud_col2:
        if wordcloud_option == "All Reviews":
            wordcloud_text = filtered_absa['original_text'].tolist()
        elif wordcloud_option == "Positive Reviews Only":
            wordcloud_text = filtered_absa[filtered_absa['predicted_sentiment'] == 'positive']['original_text'].tolist()
        elif wordcloud_option == "Negative Reviews Only":
            wordcloud_text = filtered_absa[filtered_absa['predicted_sentiment'] == 'negative']['original_text'].tolist()
        else:
            wordcloud_text = filtered_absa[filtered_absa['predicted_sentiment'] == 'neutral']['original_text'].tolist()

        if wordcloud_text:
            wordcloud_fig = create_wordcloud_matplotlib(wordcloud_text, f"Word Cloud: {wordcloud_option}")
            if wordcloud_fig:
                st.pyplot(wordcloud_fig, clear_figure=True)
            else:
                st.info("Word cloud generation requires the 'wordcloud' library. Install with: pip install wordcloud")
        else:
            st.warning("No text available for the selected option.")

    # Detailed analysis section
    st.markdown("---")
    st.subheader("📋 Detailed Analysis")

    tab1, tab2, tab3 = st.tabs(["📊 ABSA Results", "📈 Aspect Summary", "💬 Review Examples"])

    with tab1:
        st.markdown("#### Recent ABSA Predictions")
        display_cols = ['aspect', 'predicted_sentiment', 'original_text']
        if 'confidence' in filtered_absa.columns:
            display_cols.insert(2, 'confidence')
        
        st.dataframe(
            filtered_absa[display_cols].head(20),
            use_container_width=True,
            height=400
        )

        # Download button for filtered results
        csv_data = filtered_absa.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Results as CSV",
            data=csv_data,
            file_name="filtered_absa_results.csv",
            mime="text/csv"
        )

    with tab2:
        st.markdown("#### Aspect-wise Statistics")
        
        for aspect in sorted(filtered_absa['aspect'].unique()):
            aspect_data = filtered_absa[filtered_absa['aspect'] == aspect]
            
            with st.expander(f"📋 {aspect.title()} Analysis ({len(aspect_data)} reviews)"):
                # Sentiment distribution
                sentiment_dist = aspect_data['predicted_sentiment'].value_counts()
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Sentiment Distribution:**")
                    for sent, count in sentiment_dist.items():
                        percentage = count/len(aspect_data)*100
                        st.write(f"- {sent.title()}: {count} ({percentage:.1f}%)")
                
                with col2:
                    if 'confidence' in aspect_data.columns:
                        avg_conf = aspect_data['confidence'].mean()
                        st.metric("Average Confidence", f"{avg_conf:.3f}")
                    else:
                        st.metric("Total Reviews", len(aspect_data))
                
                # Sample reviews for this aspect
                st.write("**Sample Reviews:**")
                sample_reviews = aspect_data['original_text'].head(3)
                for i, review in enumerate(sample_reviews, 1):
                    truncated = review[:150] + "..." if len(review) > 150 else review
                    st.write(f"{i}. *{truncated}*")

    with tab3:
        st.markdown("#### Review Examples by Sentiment")

        for sentiment in selected_sentiments:
            if sentiment in filtered_absa['predicted_sentiment'].values:
                st.markdown(f"**{sentiment.title()} Reviews:**")
                examples = filtered_absa[filtered_absa['predicted_sentiment'] == sentiment]['original_text'].unique()[:5]
                
                for i, example in enumerate(examples, 1):
                    with st.container():
                        truncated = example[:300] + "..." if len(example) > 300 else example
                        st.write(f"**{i}.** {truncated}")
                        st.markdown("---")

    # Export section
    st.markdown("---")
    st.subheader("💾 Export & Summary")

    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Summary statistics
        summary_stats = {
            "Metric": [
                "Total Reviews Analyzed",
                "Total Aspect Predictions", 
                "Unique Aspects Identified",
                "Positive Sentiment %",
                "Negative Sentiment %",
                "Neutral Sentiment %"
            ],
            "Value": [
                filtered_absa['review_id'].nunique(),
                len(filtered_absa),
                filtered_absa['aspect'].nunique(),
                f"{(filtered_absa['predicted_sentiment'] == 'positive').mean() * 100:.1f}%",
                f"{(filtered_absa['predicted_sentiment'] == 'negative').mean() * 100:.1f}%",
                f"{(filtered_absa['predicted_sentiment'] == 'neutral').mean() * 100:.1f}%"
            ]
        }
        
        if 'confidence' in filtered_absa.columns:
            summary_stats["Metric"].append("Average Confidence Score")
            summary_stats["Value"].append(f"{filtered_absa['confidence'].mean():.3f}")

        summary_df = pd.DataFrame(summary_stats)
        
        # Ensure Arrow-compat by stringifying mixed-type column
        summary_df['Value'] = summary_df['Value'].astype(str)
        st.markdown("#### 📊 Analysis Summary")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### 🔝 Top Aspects")
        top_aspects = filtered_absa['aspect'].value_counts().head(5)
        for aspect, count in top_aspects.items():
            st.write(f"**{aspect.title()}**: {count}")

    with col3:
        st.markdown("#### 📈 Quick Stats")
        total_reviews = filtered_absa['review_id'].nunique()
        avg_aspects_per_review = len(filtered_absa) / total_reviews if total_reviews > 0 else 0
        
        st.metric("Avg Aspects per Review", f"{avg_aspects_per_review:.1f}")
        
        if 'confidence' in filtered_absa.columns:
            high_conf_pct = (filtered_absa['confidence'] >= 0.8).mean() * 100
            st.metric("High Confidence %", f"{high_conf_pct:.1f}%")

    # Final download section
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        summary_csv = summary_df.to_csv(index=False)
        st.download_button(
            label="📊 Download Summary Statistics",
            data=summary_csv,
            file_name="absa_summary_statistics.csv",
            mime="text/csv"
        )

    with col2:
        aspect_summary_data = []
        for aspect in filtered_absa['aspect'].unique():
            aspect_data = filtered_absa[filtered_absa['aspect'] == aspect]
            sentiment_dist = aspect_data['predicted_sentiment'].value_counts()
            aspect_summary_data.append({
                'aspect': aspect,
                'total_reviews': len(aspect_data),
                'positive': sentiment_dist.get('positive', 0),
                'negative': sentiment_dist.get('negative', 0),
                'neutral': sentiment_dist.get('neutral', 0),
                'avg_confidence': aspect_data['confidence'].mean() if 'confidence' in aspect_data.columns else None
            })
        
        aspect_summary_df = pd.DataFrame(aspect_summary_data)
        aspect_csv = aspect_summary_df.to_csv(index=False)
        st.download_button(
            label="📋 Download Aspect Summary",
            data=aspect_csv,
            file_name="aspect_summary.csv",
            mime="text/csv"
        )

    with col3:
        st.download_button(
            label="📥 Download All Results",
            data=filtered_absa.to_csv(index=False),
            file_name="complete_absa_results.csv",
            mime="text/csv"
        )

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>Amazon Reviews ABSA Dashboard | Built with Streamlit & Plotly</p>
        <p>Analyze customer sentiment across different product aspects</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()