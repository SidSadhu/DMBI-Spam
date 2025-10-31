import re
import string
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class TextPreprocessor:
    """
    Handles text cleaning and preprocessing for spam detection
    """
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        
    def clean_text(self, text: str) -> str:
        """
        Clean and preprocess a single text message
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers
        text = re.sub(r'\b\d{10,}\b', '', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def remove_stopwords(self, text: str) -> str:
        """
        Remove stopwords from text
        """
        words = text.split()
        filtered_words = [word for word in words if word not in self.stop_words]
        return ' '.join(filtered_words)
    
    def stem_text(self, text: str) -> str:
        """
        Apply stemming to text
        """
        words = text.split()
        stemmed_words = [self.stemmer.stem(word) for word in words]
        return ' '.join(stemmed_words)
    
    def preprocess_text(self, text: str, remove_stopwords: bool = True, 
                       apply_stemming: bool = True) -> str:
        """
        Complete preprocessing pipeline for a single text
        """
        # Clean text
        text = self.clean_text(text)
        
        # Remove stopwords
        if remove_stopwords:
            text = self.remove_stopwords(text)
        
        # Apply stemming
        if apply_stemming:
            text = self.stem_text(text)
        
        return text
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str,
                           remove_stopwords: bool = True,
                           apply_stemming: bool = True) -> pd.DataFrame:
        """
        Preprocess all texts in a dataframe
        """
        df_copy = df.copy()
        df_copy['cleaned_text'] = df_copy[text_column].apply(
            lambda x: self.preprocess_text(x, remove_stopwords, apply_stemming)
        )
        return df_copy
    
    def get_text_statistics(self, df: pd.DataFrame, text_column: str) -> dict:
        """
        Get statistics about text data
        """
        df['message_length'] = df[text_column].apply(len)
        df['word_count'] = df[text_column].apply(lambda x: len(str(x).split()))
        
        stats = {
            'avg_message_length': round(df['message_length'].mean(), 2),
            'max_message_length': df['message_length'].max(),
            'min_message_length': df['message_length'].min(),
            'avg_word_count': round(df['word_count'].mean(), 2),
            'max_word_count': df['word_count'].max(),
            'min_word_count': df['word_count'].min()
        }
        
        return stats
