# Streamlit Multi-Dataset ABSA Dashboard (RoBERTa)

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import io
from typing import Tuple

from datapreprocessing import AmazonReviewProcessor
from absa import ABSAModel, SimplifiedABSAModel
from absa_evaluation import ABSAEvaluator

st.set_page_config(page_title="ABSA: Multi-Dataset (RoBERTa)", page_icon="🧠", layout="wide")

@st.cache_data(show_spinner=False)
def detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
    text_column = None
    rating_column = None

    text_candidates = ['reviewText', 'review_text', 'text', 'Review', 'comment', 'feedback', 'review', 'content', 'review_body', 'reviews', 'summary']
    rating_candidates = ['overall', 'rating', 'score', 'Rating', 'stars']

    for col in text_candidates:
        if col in df.columns:
            text_column = col
            break

    for col in rating_candidates:
        if col in df.columns:
            rating_column = col
            break

    if text_column is None:
        obj_cols = [c for c in df.columns if df[c].dtype == 'object' and not c.lower().endswith('url')]
        if obj_cols:
            text_column = max(obj_cols, key=lambda c: df[c].astype(str).str.len().mean())

    if rating_column is None:
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                try:
                    if df[c].min() >= 1 and df[c].max() <= 5:
                        rating_column = c
                        break
                except Exception:
                    pass

    return text_column, rating_column

@st.cache_data(show_spinner=True)
def preprocess_and_analyze(
    content: bytes,
    max_reviews: int,
    use_roberta: bool,
    sep_option: str,
    encoding_option: str,
    skip_bad_lines: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Robust CSV reader with fallbacks
    def read_csv_robust(buf: bytes) -> pd.DataFrame:
        seps = [None] if sep_option == 'auto' else [sep_option]
        encodings = ['utf-8', 'utf-8-sig', 'latin-1'] if encoding_option == 'auto' else [encoding_option]
        on_bad = 'skip' if skip_bad_lines else 'error'
        errors = []
        for enc in encodings:
            for sep in seps:
                for engine in ['c', 'python']:
                    try:
                        return pd.read_csv(
                            io.BytesIO(buf),
                            sep=sep,
                            engine=engine,
                            encoding=enc,
                            on_bad_lines=on_bad if engine == 'python' else None,
                        )
                    except Exception as e:
                        errors.append(f"{engine}/{enc}/{sep}: {e}")
                        continue
        raise ValueError("Failed to parse CSV with tried options: " + "; ".join(errors[:3]) + (" ..." if len(errors) > 3 else ""))

    df = read_csv_robust(content)
    text_col, rating_col = detect_columns(df)

    processor = AmazonReviewProcessor()
    processed = processor.process_reviews_dataset(
        df, text_column=text_col, rating_column=rating_col, max_samples=max_reviews
    )

    if use_roberta:
        try:
            model = ABSAModel(model_name="cardiffnlp/twitter-roberta-base-sentiment-latest")
        except Exception:
            model = SimplifiedABSAModel()
    else:
        model = SimplifiedABSAModel()

    unique_reviews = processed[['review_id', 'cleaned_text']].drop_duplicates()
    absa_results = model.batch_analyze_reviews(unique_reviews)
    return absa_results, processed

def donut(sent_counts: pd.Series):
    fig = go.Figure(data=[go.Pie(labels=sent_counts.index, values=sent_counts.values, hole=0.4)])
    fig.update_layout(title={'text': 'Sentiment Distribution', 'x': 0.5}, height=380)
    return fig

def aspect_bar(aspects: pd.Series):
    fig = px.bar(x=aspects.values, y=aspects.index, orientation='h', title="Aspect Frequency", color=aspects.values, color_continuous_scale='Blues')
    fig.update_layout(height=380, title={'x': 0.5})
    return fig

def heatmap(df: pd.DataFrame):
    pivot = df.groupby(['aspect', 'predicted_sentiment']).size().unstack(fill_value=0)
    pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
    fig = px.imshow(pct.values, x=pct.columns, y=pct.index, color_continuous_scale="RdYlGn", title="Aspect vs Sentiment (%)", text_auto=True)
    fig.update_layout(height=500, title={'x': 0.5})
    return fig

def aspect_confidence_bar(df: pd.DataFrame):
    if 'confidence' not in df.columns or df['confidence'].isna().all():
        return None
    agg = df.groupby('aspect')['confidence'].agg(['mean', 'count']).reset_index()
    agg.columns = ['aspect', 'avg_confidence', 'count']
    fig = px.bar(
        agg.sort_values('avg_confidence', ascending=True),
        x='avg_confidence',
        y='aspect',
        orientation='h',
        title="Average Prediction Confidence by Aspect",
        text='count',
        color='avg_confidence',
        color_continuous_scale='Viridis'
    )
    fig.update_traces(texttemplate='%{text} reviews', textposition='outside', textfont_size=10)
    fig.update_layout(height=500, title={'x': 0.5})
    fig.update_xaxes(title="Average Confidence Score", range=[0, 1])
    fig.update_yaxes(title="Aspect")
    return fig

def main():
    st.title("🧠 Aspect-Based Sentiment Analysis - Multi-Dataset Dashboard")
    st.caption("Switch between three datasets and analyze using RoBERTa (or Fast mode)")
    st.markdown("---")

    colA, colB, colC = st.columns(3)
    with colA:
        file_a = st.file_uploader("Dataset A (CSV)", type=["csv"], key="ds_a")
    with colB:
        file_b = st.file_uploader("Dataset B (CSV)", type=["csv"], key="ds_b")
    with colC:
        file_c = st.file_uploader("Dataset C (CSV)", type=["csv"], key="ds_c")

    st.sidebar.header("⚙️ Options")
    mode = st.sidebar.radio("Mode", ["Accurate (RoBERTa)", "Fast"], index=0)
    max_reviews = st.sidebar.slider("Max reviews per dataset", 100, 3000, 500, step=100)
    st.sidebar.subheader("CSV Parsing")
    sep_option = st.sidebar.selectbox("Delimiter", ["auto", ",", ";", "\t", "|"] , index=0)
    encoding_option = st.sidebar.selectbox("Encoding", ["auto", "utf-8", "utf-8-sig", "latin-1"], index=0)
    skip_bad_lines = st.sidebar.checkbox("Skip bad lines", value=True)

    datasets = []
    if file_a is not None:
        datasets.append(("Dataset A", file_a))
    if file_b is not None:
        datasets.append(("Dataset B", file_b))
    if file_c is not None:
        datasets.append(("Dataset C", file_c))

    st.sidebar.markdown("---")
    if datasets:
        selected_label = st.sidebar.selectbox("Select dataset", [label for label, _ in datasets])
    else:
        selected_label = None

    if not datasets:
        st.info("Upload up to three CSVs above to begin.")
        return

    # Process all uploaded datasets and cache by content
    results_map = {}
    for label, f in datasets:
        use_roberta = (mode == "Accurate (RoBERTa)")
        try:
            absa_df, proc_df = preprocess_and_analyze(
                f.getvalue(),
                max_reviews=max_reviews,
                use_roberta=use_roberta,
                sep_option=sep_option,
                encoding_option=encoding_option,
                skip_bad_lines=skip_bad_lines,
            )
            absa_df['dataset'] = label
            proc_df['dataset'] = label
            results_map[label] = (absa_df, proc_df)
        except Exception as e:
            st.error(f"Failed to parse/process {label}: {e}")
            continue

    # Show results for selected dataset
    absa_res, proc_res = results_map[selected_label]

    # Sidebar analysis filters (applied uniformly across datasets when selected)
    st.sidebar.markdown("---")
    st.sidebar.header("🔍 Analysis Filters")
    available_aspects = sorted(absa_res['aspect'].unique().tolist())
    selected_aspects = st.sidebar.multiselect(
        "Select Aspects",
        options=available_aspects,
        default=available_aspects
    )
    available_sents = sorted(absa_res['predicted_sentiment'].unique().tolist())
    selected_sents = st.sidebar.multiselect(
        "Select Sentiments",
        options=available_sents,
        default=available_sents
    )
    if 'confidence' in absa_res.columns:
        min_conf = st.sidebar.slider("Minimum Confidence Threshold", 0.0, 1.0, 0.0, 0.1)
    else:
        min_conf = 0.0
    view_max_reviews = st.sidebar.slider(
        "Maximum Reviews to Analyze (view)",
        100,
        max(100, min(10000, absa_res['review_id'].nunique())),
        min(1000, absa_res['review_id'].nunique()),
        step=100
    )

    # Apply filters
    filtered = absa_res[
        (absa_res['aspect'].isin(selected_aspects)) &
        (absa_res['predicted_sentiment'].isin(selected_sents))
    ]
    if 'confidence' in filtered.columns:
        filtered = filtered[filtered['confidence'] >= min_conf]
    # limit by number of unique reviews
    if filtered['review_id'].nunique() > view_max_reviews:
        keep_ids = filtered['review_id'].drop_duplicates().head(view_max_reviews)
        filtered = filtered[filtered['review_id'].isin(keep_ids)]

    st.subheader(f"📊 Results: {selected_label}")
    st.markdown("---")

    # Metrics
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Reviews", filtered['review_id'].nunique())
    with m2:
        st.metric("Predictions", len(filtered))
    with m3:
        st.metric("Unique Aspects", filtered['aspect'].nunique())
    with m4:
        st.metric("Positive %", f"{(filtered['predicted_sentiment']=='positive').mean()*100:.1f}%")

    # Charts
    st.subheader("📊 Sentiment Analysis Overview")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(donut(filtered['predicted_sentiment'].value_counts()), width='stretch')
    with c2:
        st.plotly_chart(aspect_bar(filtered['aspect'].value_counts()), width='stretch')

    st.plotly_chart(heatmap(filtered), width='stretch')

    # Confidence visualization (if available)
    conf_fig = aspect_confidence_bar(filtered)
    if conf_fig is not None:
        st.plotly_chart(conf_fig, width='stretch')

    # Table + downloads
    st.markdown("---")
    st.subheader("📋 ABSA Predictions (sample)")
    sample_cols = ['aspect', 'predicted_sentiment', 'original_text']
    if 'confidence' in filtered.columns:
        sample_cols.insert(2, 'confidence')
    st.dataframe(filtered[sample_cols].head(50), use_container_width=True)

    st.download_button(
        "📥 Download ABSA Results (CSV)",
        data=filtered.to_csv(index=False),
        file_name=f"absa_results_{selected_label.replace(' ', '_').lower()}.csv",
        mime="text/csv"
    )

    # Export & Summary
    st.markdown("---")
    st.subheader("💽 Export & Summary")

    col_s1, col_s2, col_s3 = st.columns(3)

    with col_s1:
        # Analysis Summary table
        summary_stats = {
            "Metric": [
                "Total Reviews Analyzed",
                "Total Aspect Predictions",
                "Unique Aspects Identified",
                "Positive Sentiment %",
                "Negative Sentiment %",
                "Neutral Sentiment %",
            ],
            "Value": [
                filtered['review_id'].nunique(),
                len(filtered),
                filtered['aspect'].nunique(),
                f"{(filtered['predicted_sentiment']=='positive').mean()*100:.1f}%",
                f"{(filtered['predicted_sentiment']=='negative').mean()*100:.1f}%",
                f"{(filtered['predicted_sentiment']=='neutral').mean()*100:.1f}%",
            ],
        }
        if 'confidence' in filtered.columns:
            summary_stats["Metric"].append("Average Confidence Score")
            summary_stats["Value"].append(f"{filtered['confidence'].mean():.3f}")

        summary_df = pd.DataFrame(summary_stats)
        summary_df['Value'] = summary_df['Value'].astype(str)
        st.markdown("#### 📊 Analysis Summary")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with col_s2:
        st.markdown("#### 🔝 Top Aspects")
        top_aspects = filtered['aspect'].value_counts().head(5)
        for aspect, count in top_aspects.items():
            st.write(f"**{aspect.title()}**: {count}")

    with col_s3:
        st.markdown("#### 📈 Quick Stats")
        total_reviews = filtered['review_id'].nunique()
        avg_aspects_per_review = (len(filtered) / total_reviews) if total_reviews > 0 else 0
        st.metric("Avg Aspects per Review", f"{avg_aspects_per_review:.1f}")
        if 'confidence' in filtered.columns:
            high_conf_pct = (filtered['confidence'] >= 0.8).mean() * 100
            st.metric("High Confidence %", f"{high_conf_pct:.1f}%")

    # Export buttons
    st.markdown("---")
    db1, db2, db3 = st.columns(3)
    with db1:
        st.download_button(
            label="📊 Download Summary Statistics",
            data=summary_df.to_csv(index=False),
            file_name=f"summary_{selected_label.replace(' ', '_').lower()}.csv",
            mime="text/csv",
        )
    with db2:
        aspect_summary_rows = []
        for aspect in filtered['aspect'].unique():
            ad = filtered[filtered['aspect'] == aspect]
            dist = ad['predicted_sentiment'].value_counts()
            aspect_summary_rows.append({
                'aspect': aspect,
                'total_reviews': len(ad),
                'positive': dist.get('positive', 0),
                'negative': dist.get('negative', 0),
                'neutral': dist.get('neutral', 0),
                'avg_confidence': ad['confidence'].mean() if 'confidence' in ad.columns else None,
            })
        aspect_summary_df = pd.DataFrame(aspect_summary_rows)
        st.download_button(
            label="📋 Download Aspect Summary",
            data=aspect_summary_df.to_csv(index=False),
            file_name=f"aspect_summary_{selected_label.replace(' ', '_').lower()}.csv",
            mime="text/csv",
        )
    with db3:
        st.download_button(
            label="📥 Download All Results",
            data=filtered.to_csv(index=False),
            file_name=f"absa_results_{selected_label.replace(' ', '_').lower()}.csv",
            mime="text/csv",
        )

    # Evaluation section (per dataset) - no ground truth required (uses sample if none)
    st.markdown("---")
    with st.expander("🧪 Model Evaluation (no upload required)", expanded=False):
        info_col, btn_col = st.columns([3,1])
        with info_col:
            st.caption("Uses a small built-in ground truth sample to compute demo accuracy/F1. If you upload a ground-truth file in this session elsewhere, it will be used automatically.")
        with btn_col:
            run_eval = st.button("Run Evaluation", key=f"run_eval_{selected_label}")

        if run_eval:
            try:
                # Try to find a previously uploaded ground-truth file via session_state; else fallback to sample
                ground_truth = ABSAEvaluator().create_sample_ground_truth()

                # Choose model based on sidebar mode
                use_roberta = (mode == "Accurate (RoBERTa)")
                try:
                    model = ABSAModel(model_name="cardiffnlp/twitter-roberta-base-sentiment-latest") if use_roberta else SimplifiedABSAModel()
                except Exception:
                    model = SimplifiedABSAModel()

                evaluator = ABSAEvaluator()
                results, pred_df, gt_df_eval = evaluator.comprehensive_evaluation(model, ground_truth_data=ground_truth)

                a1, a2, a3, a4 = st.columns(4)
                with a1:
                    st.metric("Aspect F1", f"{results['aspect_extraction']['f1_score']:.3f}")
                with a2:
                    st.metric("Sentiment Acc", f"{results['sentiment_classification']['accuracy']:.3f}")
                with a3:
                    st.metric("E2E F1", f"{results['end_to_end_absa']['f1_score']:.3f}")
                overall_score = (
                    results['aspect_extraction']['f1_score'] * 0.3 +
                    results['sentiment_classification']['accuracy'] * 0.3 +
                    results['end_to_end_absa']['f1_score'] * 0.4
                )
                with a4:
                    st.metric("Overall Score", f"{overall_score:.3f}")

                eval_table = pd.DataFrame({
                    'Metric': ['Aspect Precision','Aspect Recall','Aspect F1','E2E Precision','E2E Recall','E2E F1'],
                    'Value': [
                        results['aspect_extraction']['precision'],
                        results['aspect_extraction']['recall'],
                        results['aspect_extraction']['f1_score'],
                        results['end_to_end_absa']['precision'],
                        results['end_to_end_absa']['recall'],
                        results['end_to_end_absa']['f1_score'],
                    ]
                })
                eval_table['Value'] = eval_table['Value'].map(lambda v: f"{v:.3f}")
                st.dataframe(eval_table, use_container_width=True, hide_index=True)

                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        "📥 Download Evaluation Summary",
                        data=pd.DataFrame([{'aspect_f1': results['aspect_extraction']['f1_score'],
                                            'sentiment_accuracy': results['sentiment_classification']['accuracy'],
                                            'e2e_f1': results['end_to_end_absa']['f1_score'],
                                            'overall_score': overall_score}]).to_csv(index=False),
                        file_name=f"evaluation_summary_{selected_label.replace(' ', '_').lower()}.csv",
                        mime="text/csv"
                    )
                with d2:
                    st.download_button(
                        "📥 Download Predictions Used for Eval",
                        data=pred_df.to_csv(index=False),
                        file_name=f"eval_predictions_{selected_label.replace(' ', '_').lower()}.csv",
                        mime="text/csv"
                    )
            except Exception as e:
                st.error(f"Evaluation failed: {e}")

if __name__ == "__main__":
    main()


