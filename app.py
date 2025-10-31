import streamlit as st
import pandas as pd
import numpy as np
from utils.preprocessing import TextPreprocessor
from utils.model_training import SpamClassifier
from utils.visualization import SpamVisualization
import os

# Page configuration
st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #21808D;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #5E5240;
        text-align: center;
        margin-bottom: 2rem;
    }
    .spam-box {
        background-color: #FF545920;
        border: 2px solid #FF5459;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .ham-box {
        background-color: #21808D20;
        border: 2px solid #21808D;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">📧 Spam Email Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Using Naive Bayes Classifier for Email Classification</div>', unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Info about sample data
    st.info("📊 Using built-in sample email data with Naive Bayes classifier")
    
    st.markdown("---")
    
    # Preprocessing options
    st.subheader("🔧 Preprocessing Options")
    
    remove_stopwords = st.checkbox("Remove Stopwords", value=True)
    apply_stemming = st.checkbox("Apply Stemming", value=True)
    
    st.markdown("---")
    
    # Vectorization method - Keep both options
    st.subheader("📊 Vectorization Method")
    
    vectorization_method = st.selectbox(
        "Choose Vectorizer",
        ['TF-IDF', 'Count Vectorizer'],
        help="TF-IDF: Weights by term importance | Count: Simple word frequency"
    )
    
    max_features = st.slider(
        "Maximum Features",
        min_value=500,
        max_value=5000,
        value=3000,
        step=500,
        help="Maximum number of words to consider"
    )
    
    st.markdown("---")
    
    # Model info - Fixed to Naive Bayes
    st.subheader("🤖 Classification Model")
    st.info("Using **Naive Bayes** classifier")
    
    st.markdown("---")
    
    # Test set size
    test_size = st.slider(
        "Test Set Size (%)",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        help="Percentage of data for testing"
    ) / 100
    
    st.markdown("---")
    
    # Training button
    train_model = st.button("🚀 Train Model", type="primary", use_container_width=True)

# Main content
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data Overview",
    "🔬 Model Training",
    "📈 Model Evaluation",
    "🎯 Live Prediction",
    "📥 Export"
])

# Load sample data automatically
np.random.seed(42)

spam_messages = [
    "Congratulations! You've won a $1000 gift card. Click here to claim now!",
    "URGENT: Your account will be suspended. Verify your identity immediately.",
    "Free entry to win iPhone 15! Text WIN to 12345",
    "You have been selected for a cash prize of $5000. Call now!",
    "Claim your free lottery ticket worth $100. Limited time offer!",
    "Act now! Get 90% discount on all medications. No prescription needed.",
    "You are a winner! Click this link to collect your prize money.",
    "CONGRATULATIONS! You've won 2 free tickets to Bahamas!",
    "Your loan has been approved. Get cash within 24 hours.",
    "Hot singles in your area want to meet you! Click here now!",
    "FREE credit check! No hidden fees! Apply now!",
    "Make $5000 per week working from home! No experience needed!",
    "WINNER WINNER! Claim your prize before it expires!",
    "Click here for a free iPad! Limited stock available!",
    "You have been pre-approved for a loan up to $50000",
] * 34

ham_messages = [
    "Hey, are you free for lunch tomorrow?",
    "The meeting has been rescheduled to 3 PM.",
    "Can you send me the project report by tonight?",
    "Thanks for your help with the presentation yesterday.",
    "Don't forget to bring the documents for the meeting.",
    "Happy birthday! Hope you have a great day!",
    "I'll be running 15 minutes late to the office.",
    "Could you please review this document when you get a chance?",
    "The team dinner is scheduled for Friday at 7 PM.",
    "Please find the attached invoice for this month.",
    "Let me know if you need any help with the assignment.",
    "The conference call is at 2 PM today.",
    "I've sent you the files you requested.",
    "Can we reschedule our meeting to next week?",
    "Thanks for attending the workshop yesterday.",
] * 34

messages = spam_messages + ham_messages
labels = ['spam'] * len(spam_messages) + ['ham'] * len(ham_messages)

df = pd.DataFrame({
    'label': labels,
    'message': messages
})

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
st.session_state.data_loaded = True
st.session_state.df = df

# TAB 1: Data Overview
with tab1:
    st.success("✅ Sample data loaded successfully!")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Messages", f"{len(df):,}")
    with col2:
        spam_count = len(df[df['label'] == 'spam'])
        st.metric("Spam Messages", f"{spam_count:,}")
    with col3:
        ham_count = len(df[df['label'] == 'ham'])
        st.metric("Ham Messages", f"{ham_count:,}")
    
    # Data preview
    st.subheader("📋 Data Preview")
    st.dataframe(df.head(20), use_container_width=True)
    
    # Label distribution
    st.subheader("📊 Label Distribution")
    visualizer = SpamVisualization()
    fig = visualizer.plot_label_distribution(df, 'label')
    st.pyplot(fig)
    
    # Text statistics
    st.subheader("📈 Text Statistics")
    preprocessor = TextPreprocessor()
    stats = preprocessor.get_text_statistics(df.copy(), 'message')
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Message Length Statistics:**")
        st.write(f"- Average: {stats['avg_message_length']} characters")
        st.write(f"- Maximum: {stats['max_message_length']} characters")
        st.write(f"- Minimum: {stats['min_message_length']} characters")
    
    with col2:
        st.write("**Word Count Statistics:**")
        st.write(f"- Average: {stats['avg_word_count']} words")
        st.write(f"- Maximum: {stats['max_word_count']} words")
        st.write(f"- Minimum: {stats['min_word_count']} words")
    
    # Message length distribution
    st.subheader("📏 Message Length Analysis")
    fig = visualizer.plot_message_length_distribution(df.copy(), 'message', 'label')
    st.pyplot(fig)
    
    # Word count distribution
    st.subheader("📊 Word Count Analysis")
    fig = visualizer.plot_word_count_distribution(df.copy(), 'message', 'label')
    st.plotly_chart(fig, use_container_width=True)
    
    # Word clouds
    st.subheader("☁️ Word Clouds")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Spam Messages**")
        spam_texts = df[df['label'] == 'spam']['message'].values
        fig = visualizer.plot_wordcloud(spam_texts, 'Most Common Words in Spam')
        st.pyplot(fig)
    
    with col2:
        st.markdown("**Ham Messages**")
        ham_texts = df[df['label'] == 'ham']['message'].values
        fig = visualizer.plot_wordcloud(ham_texts, 'Most Common Words in Ham')
        st.pyplot(fig)

# TAB 2: Model Training
with tab2:
    if train_model:
        df = st.session_state.df
        
        with st.spinner("Preprocessing text data..."):
            # Preprocess
            preprocessor = TextPreprocessor()
            df_processed = preprocessor.preprocess_dataframe(
                df, 'message', 
                remove_stopwords=remove_stopwords,
                apply_stemming=apply_stemming
            )
            
            st.success("✅ Text preprocessing completed!")
            
            # Show sample
            st.subheader("📝 Preprocessing Example")
            sample_idx = 0
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Original:**")
                st.write(df['message'].iloc[sample_idx])
            with col2:
                st.write("**Preprocessed:**")
                st.write(df_processed['cleaned_text'].iloc[sample_idx])
        
        with st.spinner("Vectorizing text..."):
            # Vectorize
            method = 'tfidf' if vectorization_method == 'TF-IDF' else 'count'
            classifier = SpamClassifier(vectorizer_type=method)
            
            # Fit vectorizer and transform
            X = classifier.vectorizer.fit_transform(df_processed['cleaned_text'])
            y = (df['label'] == 'spam').astype(int)
            
            st.success(f"✅ Text vectorized using {vectorization_method}!")
            st.write(f"**Feature Matrix Shape:** {X.shape}")
            st.write(f"**Number of Features:** {X.shape[1]}")
        
        with st.spinner("Training Naive Bayes model..."):
            # Split data
            X_train, X_test, y_train, y_test = classifier.split_data(X, y, test_size=test_size)
            
            st.write(f"📊 **Data Split:**")
            st.write(f"- Training set: {X_train.shape[0]} samples ({(1-test_size)*100:.0f}%)")
            st.write(f"- Test set: {X_test.shape[0]} samples ({test_size*100:.0f}%)")
            
            # Train only Naive Bayes
            classifier.train_model('Naive Bayes', X_train, y_train)
            
            st.success(f"✅ Naive Bayes model trained successfully!")
            
            # Store in session state
            st.session_state.classifier = classifier
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            st.session_state.X_train = X_train
            st.session_state.y_train = y_train
            st.session_state.preprocessor = preprocessor
            st.session_state.vectorization_method = vectorization_method
            st.session_state.models_trained = True
            
    else:
        st.info("👆 Click '🚀 Train Model' in the sidebar to begin training with Naive Bayes.")

# TAB 3: Model Evaluation
with tab3:
    if st.session_state.models_trained:
        classifier = st.session_state.classifier
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        
        with st.spinner("Evaluating Naive Bayes model..."):
            # Evaluate Naive Bayes
            classifier.evaluate_model('Naive Bayes', X_test, y_test)
            
            st.success("✅ Model evaluation completed!")
        
        # Get metrics
        metrics = classifier.results['Naive Bayes']
        
        # Display metrics
        st.subheader("📊 Naive Bayes Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.4f}")
        with col4:
            st.metric("F1-Score", f"{metrics['f1_score']:.4f}")
        
        # Show vectorization method used
        st.info(f"🔤 Vectorization Method: **{st.session_state.vectorization_method}**")
        
        # Visualizations
        visualizer = SpamVisualization()
        
        # Confusion matrix
        st.subheader("📊 Confusion Matrix")
        fig = visualizer.plot_confusion_matrix(
            metrics['confusion_matrix'],
            title='Confusion Matrix - Naive Bayes'
        )
        st.pyplot(fig)
        
        # Classification report
        st.subheader("📋 Classification Report")
        st.text(metrics['classification_report'])
        
        # ROC Curve
        if metrics.get('roc_auc'):
            st.subheader("📉 ROC Curve")
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = visualizer.plot_roc_curve(
                    {'fpr': metrics['fpr'], 'tpr': metrics['tpr']},
                    metrics['roc_auc']
                )
                st.pyplot(fig)
            
            with col2:
                st.metric("AUC Score", f"{metrics['roc_auc']:.4f}")
                st.markdown("""
                **AUC Interpretation:**
                - 0.90-1.00: Excellent
                - 0.80-0.90: Good
                - 0.70-0.80: Fair
                - 0.60-0.70: Poor
                - 0.50-0.60: Fail
                """)
        
    else:
        st.info("👆 Train the model first to view evaluation results.")

# TAB 4: Live Prediction
with tab4:
    if st.session_state.models_trained:
        st.subheader("🎯 Test Your Own Messages")
        
        # Fixed model - Naive Bayes
        st.info("Using **Naive Bayes** classifier for predictions")
        
        # Input methods
        input_method = st.radio("Choose Input Method", ["Single Message", "Bulk Messages"])
        
        if input_method == "Single Message":
            user_message = st.text_area(
                "Enter a message to classify:",
                height=150,
                placeholder="Type your message here..."
            )
            
            if st.button("🔍 Classify Message", type="primary"):
                if user_message.strip():
                    preprocessor = st.session_state.preprocessor
                    classifier = st.session_state.classifier
                    
                    # Preprocess
                    processed_message = preprocessor.preprocess_text(
                        user_message,
                        remove_stopwords=remove_stopwords,
                        apply_stemming=apply_stemming
                    )
                    
                    # Vectorize
                    message_vector = classifier.vectorizer.transform([processed_message])
                    
                    # Predict using Naive Bayes
                    prediction = classifier.predict('Naive Bayes', message_vector)[0]
                    
                    # Get probability
                    proba = classifier.predict_proba('Naive Bayes', message_vector)[0]
                    confidence = proba[prediction] * 100
                    
                    # Display result
                    st.markdown("---")
                    st.subheader("📊 Prediction Result")
                    
                    if prediction == 1:
                        st.markdown(f"""
                        <div class="spam-box">
                            <h2 style="color: #FF5459;">🚫 SPAM DETECTED</h2>
                            <p style="font-size: 1.2rem;">Confidence: <strong>{confidence:.2f}%</strong></p>
                            <p>This email appears to be spam. Exercise caution!</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="ham-box">
                            <h2 style="color: #21808D;">✅ LEGITIMATE EMAIL</h2>
                            <p style="font-size: 1.2rem;">Confidence: <strong>{confidence:.2f}%</strong></p>
                            <p>This email appears to be legitimate.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Show preprocessing
                    with st.expander("View Preprocessing Details"):
                        st.write("**Original Message:**")
                        st.write(user_message)
                        st.write("**Preprocessed Message:**")
                        st.write(processed_message)
                
                else:
                    st.warning("⚠️ Please enter a message to classify.")
        
        else:  # Bulk messages
            bulk_messages = st.text_area(
                "Enter multiple messages (one per line):",
                height=200,
                placeholder="Message 1\nMessage 2\nMessage 3..."
            )
            
            if st.button("🔍 Classify All Messages", type="primary"):
                if bulk_messages.strip():
                    messages_list = [msg.strip() for msg in bulk_messages.split('\n') if msg.strip()]
                    
                    if messages_list:
                        preprocessor = st.session_state.preprocessor
                        classifier = st.session_state.classifier
                        
                        # Preprocess all
                        processed_messages = [
                            preprocessor.preprocess_text(msg, remove_stopwords, apply_stemming)
                            for msg in messages_list
                        ]
                        
                        # Vectorize
                        messages_vectors = classifier.vectorizer.transform(processed_messages)
                        
                        # Predict using Naive Bayes
                        predictions = classifier.predict('Naive Bayes', messages_vectors)
                        
                        # Create results dataframe
                        results_df = pd.DataFrame({
                            'Message': messages_list,
                            'Prediction': ['SPAM' if p == 1 else 'HAM' for p in predictions]
                        })
                        
                        st.markdown("---")
                        st.subheader("📊 Bulk Prediction Results")
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Summary
                        spam_count = sum(predictions)
                        ham_count = len(predictions) - spam_count
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Messages", len(messages_list))
                        with col2:
                            st.metric("Spam Detected", spam_count)
                        with col3:
                            st.metric("Ham Messages", ham_count)
                    
                else:
                    st.warning("⚠️ Please enter at least one message.")
        
    else:
        st.info("👆 Train the model first to use live prediction.")

# TAB 5: Export
with tab5:
    if st.session_state.models_trained:
        st.subheader("📥 Export Model and Results")
        
        classifier = st.session_state.classifier
        
        # Get metrics
        metrics = classifier.results['Naive Bayes']
        
        # Summary report
        st.markdown("#### 📊 Summary Report")
        
        report = f"""
# Spam Email Detection - Analysis Report

## Dataset Information
- Total Messages: {len(st.session_state.df)}
- Spam Messages: {len(st.session_state.df[st.session_state.df['label'] == 'spam'])}
- Ham Messages: {len(st.session_state.df[st.session_state.df['label'] == 'ham'])}

## Preprocessing Configuration
- Remove Stopwords: {remove_stopwords}
- Apply Stemming: {apply_stemming}
- Vectorization Method: {st.session_state.vectorization_method}
- Maximum Features: {max_features}

## Model: Naive Bayes Classifier

## Performance Metrics
- **Accuracy:** {metrics['accuracy']:.4f}
- **Precision:** {metrics['precision']:.4f}
- **Recall:** {metrics['recall']:.4f}
- **F1-Score:** {metrics['f1_score']:.4f}
- **ROC-AUC:** {metrics.get('roc_auc', 0):.4f}

## Model Interpretation
- **Accuracy**: {metrics['accuracy']*100:.2f}% of all predictions were correct
- **Precision**: {metrics['precision']*100:.2f}% of messages predicted as spam were actually spam
- **Recall**: {metrics['recall']*100:.2f}% of actual spam messages were correctly identified
- **F1-Score**: Harmonic mean of precision and recall = {metrics['f1_score']:.4f}

---
*Report generated by Spam Email Detection System using Naive Bayes Classifier*
        """
        
        st.download_button(
            label="📄 Download Complete Report (Markdown)",
            data=report.encode('utf-8'),
            file_name="spam_detection_report.md",
            mime="text/markdown",
            use_container_width=True
        )
        
        st.markdown("---")
        st.markdown("### Report Preview")
        st.markdown(report)
        
    else:
        st.info("👆 Train the model first to export results.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #5E5240;'>
    <p>Spam Email Detection System | Built with Streamlit | DMBI Project</p>
    <p>Naive Bayes Classification for Text Analysis</p>
</div>
""", unsafe_allow_html=True)
