"""
Indexer Module
Builds Inverted Index and Positional Index from document corpus
"""

import os
import pickle
from collections import defaultdict
from preprocessor import TextPreprocessor

class Indexer:
    def __init__(self):
        """Initialize indexer with empty indexes"""
        self.inverted_index = defaultdict(set)  # term -> set of doc_ids
        self.positional_index = defaultdict(lambda: defaultdict(list))  # term -> {doc_id -> [positions]}
        self.documents = {}  # doc_id -> document content
        self.doc_lengths = {}  # doc_id -> number of terms
        self.preprocessor = TextPreprocessor()
        self.doc_counter = 0
    
    def load_documents(self, corpus_path):
        """
        Load all documents from corpus directory
        Args:
            corpus_path (str): Path to directory containing documents
        Returns:
            dict: Loaded documents {doc_id -> content}
        """
        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"Corpus path not found: {corpus_path}")
        
        documents = {}
        for filename in os.listdir(corpus_path):
            if filename.endswith('.txt'):
                filepath = os.path.join(corpus_path, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    doc_id = self.doc_counter
                    documents[doc_id] = {
                        'filename': filename,
                        'content': content
                    }
                    self.doc_counter += 1
        
        print(f"Loaded {len(documents)} documents")
        return documents
    
    def build_inverted_index(self, documents):
        """
        Build inverted index from documents
        Args:
            documents (dict): Documents to index
        """
        print("Building inverted index...")
        self.documents = documents
        
        for doc_id, doc_info in documents.items():
            content = doc_info['content']
            tokens = self.preprocessor.preprocess(content)
            
            # Store document length
            self.doc_lengths[doc_id] = len(tokens)
            
            # Add terms to inverted index
            unique_terms = set(tokens)
            for term in unique_terms:
                self.inverted_index[term].add(doc_id)
        
        print(f"Inverted index built with {len(self.inverted_index)} unique terms")
    
    def build_positional_index(self, documents):
        """
        Build positional index from documents
        Args:
            documents (dict): Documents to index
        """
        print("Building positional index...")
        self.documents = documents
        
        for doc_id, doc_info in documents.items():
            content = doc_info['content']
            tokens_with_pos = self.preprocessor.preprocess_with_positions(content)
            
            # Store document length
            self.doc_lengths[doc_id] = len(tokens_with_pos)
            
            # Add terms with positions to positional index
            for term, position in tokens_with_pos:
                self.positional_index[term][doc_id].append(position)
                # Also update inverted index
                self.inverted_index[term].add(doc_id)
        
        print(f"Positional index built with {len(self.positional_index)} unique terms")
    
    def build_indexes(self, corpus_path):
        """
        Build both inverted and positional indexes
        Args:
            corpus_path (str): Path to corpus directory
        """
        documents = self.load_documents(corpus_path)
        self.build_positional_index(documents)  # Builds both indexes
        return self
    
    def save_indexes(self, save_dir='indexes'):
        """
        Save indexes to disk
        Args:
            save_dir (str): Directory to save indexes
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Convert defaultdict to regular dict for pickling
        inverted_dict = {k: v for k, v in self.inverted_index.items()}
        positional_dict = {k: dict(v) for k, v in self.positional_index.items()}
        
        with open(os.path.join(save_dir, 'inverted_index.pkl'), 'wb') as f:
            pickle.dump(inverted_dict, f)
        
        with open(os.path.join(save_dir, 'positional_index.pkl'), 'wb') as f:
            pickle.dump(positional_dict, f)
        
        with open(os.path.join(save_dir, 'documents.pkl'), 'wb') as f:
            pickle.dump(self.documents, f)
        
        with open(os.path.join(save_dir, 'doc_lengths.pkl'), 'wb') as f:
            pickle.dump(self.doc_lengths, f)
        
        print(f"Indexes saved to {save_dir}/")
    
    def load_indexes(self, save_dir='indexes'):
        """
        Load indexes from disk
        Args:
            save_dir (str): Directory containing saved indexes
        """
        with open(os.path.join(save_dir, 'inverted_index.pkl'), 'rb') as f:
            self.inverted_index = defaultdict(set, pickle.load(f))
        
        with open(os.path.join(save_dir, 'positional_index.pkl'), 'rb') as f:
            loaded = pickle.load(f)
            self.positional_index = defaultdict(lambda: defaultdict(list))
            for term, docs in loaded.items():
                for doc_id, positions in docs.items():
                    self.positional_index[term][doc_id] = positions
        
        with open(os.path.join(save_dir, 'documents.pkl'), 'rb') as f:
            self.documents = pickle.load(f)
        
        with open(os.path.join(save_dir, 'doc_lengths.pkl'), 'rb') as f:
            self.doc_lengths = pickle.load(f)
        
        print(f"Indexes loaded from {save_dir}/")
        return self
    
    def get_stats(self):
        """Get index statistics"""
        return {
            'num_documents': len(self.documents),
            'num_unique_terms': len(self.inverted_index),
            'avg_doc_length': sum(self.doc_lengths.values()) / len(self.doc_lengths) if self.doc_lengths else 0
        }


# Example usage
if __name__ == "__main__":
    # Build indexes
    indexer = Indexer()
    indexer.build_indexes('data/corpus')
    indexer.save_indexes('indexes')
    
    # Print statistics
    stats = indexer.get_stats()
    print("\nIndex Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")