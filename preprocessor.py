"""
Text Preprocessing Module
Handles tokenization, stop word removal, and stemming
"""

import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

class TextPreprocessor:
    def __init__(self):
        """Initialize preprocessor with stop words and stemmer"""
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
    
    def tokenize(self, text):
        """
        Tokenize text into individual words
        Args:
            text (str): Input text
        Returns:
            list: List of tokens
        """
        # Convert to lowercase and tokenize
        tokens = word_tokenize(text.lower())
        # Keep only alphanumeric tokens
        tokens = [token for token in tokens if token.isalnum()]
        return tokens
    
    def remove_stopwords(self, tokens):
        """
        Remove stop words from token list
        Args:
            tokens (list): List of tokens
        Returns:
            list: Filtered tokens without stop words
        """
        return [token for token in tokens if token not in self.stop_words]
    
    def stem_tokens(self, tokens):
        """
        Apply stemming to tokens
        Args:
            tokens (list): List of tokens
        Returns:
            list: Stemmed tokens
        """
        return [self.stemmer.stem(token) for token in tokens]
    
    def preprocess(self, text):
        """
        Complete preprocessing pipeline: tokenize -> remove stopwords -> stem
        Args:
            text (str): Input text
        Returns:
            list: Processed tokens
        """
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        tokens = self.stem_tokens(tokens)
        return tokens
    
    def preprocess_with_positions(self, text):
        """
        Preprocess text while maintaining original positions
        Args:
            text (str): Input text
        Returns:
            list: List of tuples (token, position)
        """
        # Tokenize first
        raw_tokens = word_tokenize(text.lower())
        
        # Process tokens with position tracking
        processed = []
        position = 0
        
        for token in raw_tokens:
            if token.isalnum() and token not in self.stop_words:
                stemmed = self.stemmer.stem(token)
                processed.append((stemmed, position))
            position += 1
        
        return processed


# Utility function for quick preprocessing
def preprocess_text(text):
    """Quick preprocessing function"""
    preprocessor = TextPreprocessor()
    return preprocessor.preprocess(text)