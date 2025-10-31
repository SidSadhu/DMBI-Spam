import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from wordcloud import WordCloud

class SpamVisualization:
    """
    Visualization tools for spam detection analysis
    """
    
    def __init__(self):
        self.colors = ['#21808D', '#32B8C6', '#5E5240', '#FCFCF9']
        sns.set_palette(sns.color_palette(self.colors))
        
    def plot_label_distribution(self, df: pd.DataFrame, label_column: str):
        """
        Plot distribution of spam vs ham messages
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Count plot
        label_counts = df[label_column].value_counts()
        ax1.bar(label_counts.index, label_counts.values, color=['#21808D', '#FF5459'])
        ax1.set_xlabel('Label', fontsize=12)
        ax1.set_ylabel('Count', fontsize=12)
        ax1.set_title('Message Distribution', fontsize=14, fontweight='bold')
        for i, v in enumerate(label_counts.values):
            ax1.text(i, v + 50, str(v), ha='center', fontweight='bold')
        
        # Pie chart
        colors_pie = ['#21808D', '#FF5459']
        ax2.pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%',
                colors=colors_pie, startangle=90)
        ax2.set_title('Message Percentage', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def plot_message_length_distribution(self, df: pd.DataFrame, text_column: str, 
                                        label_column: str):
        """
        Plot message length distribution by class
        """
        df['message_length'] = df[text_column].apply(len)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for label in df[label_column].unique():
            data = df[df[label_column] == label]['message_length']
            ax.hist(data, bins=50, alpha=0.6, label=label)
        
        ax.set_xlabel('Message Length (characters)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Message Length Distribution by Class', fontsize=14, fontweight='bold')
        ax.legend()
        plt.tight_layout()
        return fig
    
    def plot_word_count_distribution(self, df: pd.DataFrame, text_column: str,
                                    label_column: str):
        """
        Plot word count distribution by class
        """
        df['word_count'] = df[text_column].apply(lambda x: len(str(x).split()))
        
        fig = px.box(df, x=label_column, y='word_count',
                    color=label_column,
                    title='Word Count Distribution by Class',
                    labels={'word_count': 'Number of Words', label_column: 'Label'},
                    color_discrete_sequence=['#21808D', '#FF5459'])
        
        fig.update_layout(showlegend=False, height=500)
        return fig
    
    def plot_wordcloud(self, texts, title='Word Cloud'):
        """
        Generate word cloud from texts
        """
        text_combined = ' '.join(texts)
        
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            colormap='viridis',
            max_words=100
        ).generate(text_combined)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrix(self, cm, labels=['Ham', 'Spam'], title='Confusion Matrix'):
        """
        Plot confusion matrix heatmap
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': 'Count'}, ax=ax)
        
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_roc_curve(self, roc_data: dict, auc_score: float):
        """
        Plot ROC curve
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(roc_data['fpr'], roc_data['tpr'], 
               color='#21808D', linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random Classifier')
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        return fig
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame):
        """
        Bar chart of evaluation metrics
        """
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        fig = go.Figure()
        
        for metric in metric_names:
            if metric in comparison_df.columns:
                fig.add_trace(go.Bar(
                    name=metric,
                    x=comparison_df['Model'],
                    y=comparison_df[metric],
                    text=comparison_df[metric].round(3),
                    textposition='outside'
                ))
        
        fig.update_layout(
            title='Model Performance Comparison',
            xaxis_title='Model',
            yaxis_title='Score',
            barmode='group',
            height=500,
            yaxis=dict(range=[0, 1.1])
        )
        
        return fig
    
    def plot_roc_curves(self, results: dict):
        """
        Plot ROC curves for multiple models
        """
        fig = go.Figure()
        
        for model_name, metrics in results.items():
            if 'fpr' in metrics and 'tpr' in metrics:
                fig.add_trace(go.Scatter(
                    x=metrics['fpr'],
                    y=metrics['tpr'],
                    mode='lines',
                    name=f"{model_name} (AUC = {metrics['roc_auc']:.3f})"
                ))
        
        # Add diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='gray')
        ))
        
        fig.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=600,
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1])
        )
        
        return fig
