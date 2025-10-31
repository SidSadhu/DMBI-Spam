import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report,
    roc_curve, auc, roc_auc_score
)
import joblib

class SpamClassifier:
    """
    Trains and evaluates multiple classification models for spam detection
    """
    
    def __init__(self, vectorizer_type: str = 'tfidf'):
        """
        Initialize classifier
        
        Parameters:
        -----------
        vectorizer_type : str
            Type of vectorizer ('tfidf' or 'count')
        """
        self.vectorizer_type = vectorizer_type
        
        if vectorizer_type == 'tfidf':
            self.vectorizer = TfidfVectorizer(max_features=3000, min_df=5, max_df=0.8)
        else:
            self.vectorizer = CountVectorizer(max_features=3000, min_df=5, max_df=0.8)
        
        self.models = {
            'Naive Bayes': MultinomialNB(),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
        }
        
        self.trained_models = {}
        self.results = {}
        
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split data into train and test sets
        """
        return train_test_split(X, y, test_size=test_size, 
                              random_state=random_state, stratify=y)
    
    def train_model(self, model_name: str, X_train, y_train):
        """
        Train a specific model
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found!")
        
        model = self.models[model_name]
        model.fit(X_train, y_train)
        self.trained_models[model_name] = model
        
        return model
    
    def train_all_models(self, X_train, y_train):
        """
        Train all available models
        """
        for model_name in self.models.keys():
            self.train_model(model_name, X_train, y_train)
    
    def evaluate_model(self, model_name: str, X_test, y_test):
        """
        Evaluate a trained model
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained!")
        
        model = self.trained_models[model_name]
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        # Add ROC AUC if probability predictions available
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
            metrics['fpr'], metrics['tpr'], metrics['thresholds'] = roc_curve(y_test, y_pred_proba)
        
        self.results[model_name] = metrics
        return metrics
    
    def evaluate_all_models(self, X_test, y_test):
        """
        Evaluate all trained models
        """
        for model_name in self.trained_models.keys():
            self.evaluate_model(model_name, X_test, y_test)
    
    def get_comparison_dataframe(self):
        """
        Get comparison dataframe of all models
        """
        if not self.results:
            raise ValueError("No models evaluated yet!")
        
        comparison_data = []
        for model_name, metrics in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': round(metrics['accuracy'], 4),
                'Precision': round(metrics['precision'], 4),
                'Recall': round(metrics['recall'], 4),
                'F1-Score': round(metrics['f1_score'], 4),
                'ROC-AUC': round(metrics.get('roc_auc', 0), 4)
            })
        
        return pd.DataFrame(comparison_data).sort_values('Accuracy', ascending=False)
    
    def get_best_model(self, metric='accuracy'):
        """
        Get the best performing model based on a metric
        """
        if not self.results:
            raise ValueError("No models evaluated yet!")
        
        best_model_name = max(self.results.keys(), 
                            key=lambda x: self.results[x][metric])
        
        return best_model_name, self.trained_models[best_model_name]
    
    def predict(self, model_name: str, X):
        """
        Make predictions using a trained model
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained!")
        
        return self.trained_models[model_name].predict(X)
    
    def predict_proba(self, model_name: str, X):
        """
        Get prediction probabilities
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained!")
        
        model = self.trained_models[model_name]
        if hasattr(model, 'predict_proba'):
            return model.predict_proba(X)
        else:
            raise ValueError(f"Model {model_name} doesn't support probability predictions")
    
    def save_model(self, model_name: str, filepath: str):
        """
        Save a trained model to disk
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained!")
        
        joblib.dump(self.trained_models[model_name], filepath)
    
    def load_model(self, model_name: str, filepath: str):
        """
        Load a trained model from disk
        """
        self.trained_models[model_name] = joblib.load(filepath)
