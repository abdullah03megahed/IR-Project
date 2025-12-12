"""
Retrieval Module
Implements Boolean Retrieval, Phrase Queries, and Soundex Search
"""

import re
from preprocessor import TextPreprocessor
from soundex import SoundexIndex

class RetrievalEngine:
    def __init__(self, indexer):
        """
        Initialize retrieval engine with indexer
        Args:
            indexer: Indexer object with inverted and positional indexes
        """
        self.indexer = indexer
        self.preprocessor = TextPreprocessor()
        self.soundex_index = SoundexIndex(indexer)
        self.retrieval_steps = []  # For step-by-step display
    
    def clear_steps(self):
        """Clear retrieval steps"""
        self.retrieval_steps = []
    
    def add_step(self, step_description):
        """Add a step to retrieval process"""
        self.retrieval_steps.append(step_description)
    
    def boolean_retrieval(self, query):
        """
        Execute Boolean query (AND, OR, NOT)
        Args:
            query (str): Boolean query (e.g., "term1 AND term2", "term1 OR term2")
        Returns:
            tuple: (set of doc_ids, retrieval_steps)
        """
        self.clear_steps()
        self.add_step(f"Original query: {query}")
        
        # Parse query for operators
        query = query.strip()
        
        # Handle NOT operator
        if query.startswith("NOT "):
            term = query[4:].strip()
            return self._process_not(term)
        
        # Handle AND operator
        if " AND " in query:
            terms = [t.strip() for t in query.split(" AND ")]
            return self._process_and(terms)
        
        # Handle OR operator
        if " OR " in query:
            terms = [t.strip() for t in query.split(" OR ")]
            return self._process_or(terms)
        
        # Single term query
        return self._process_single_term(query)
    
    def _process_single_term(self, term):
        """Process single term query"""
        # Preprocess term
        processed_terms = self.preprocessor.preprocess(term)
        
        if not processed_terms:
            self.add_step("No terms after preprocessing")
            return set(), self.retrieval_steps
        
        processed_term = processed_terms[0]
        self.add_step(f"Preprocessed term: {processed_term}")
        
        # Retrieve posting list
        posting_list = self.indexer.inverted_index.get(processed_term, set())
        self.add_step(f"Retrieved posting list: {sorted(posting_list) if posting_list else 'empty'}")
        
        return posting_list, self.retrieval_steps
    
    def _process_and(self, terms):
        """Process AND query (intersection)"""
        self.add_step(f"Processing AND query with terms: {terms}")
        
        # Preprocess all terms
        processed_sets = []
        for term in terms:
            processed_terms = self.preprocessor.preprocess(term)
            if processed_terms:
                processed_term = processed_terms[0]
                posting_list = self.indexer.inverted_index.get(processed_term, set())
                processed_sets.append(posting_list)
                self.add_step(f"Term '{term}' -> '{processed_term}': {sorted(posting_list) if posting_list else 'empty'}")
        
        if not processed_sets:
            self.add_step("No valid terms found")
            return set(), self.retrieval_steps
        
        # Intersection of all posting lists
        result = processed_sets[0]
        for posting_set in processed_sets[1:]:
            result = result.intersection(posting_set)
        
        self.add_step(f"AND intersection result: {sorted(result) if result else 'empty'}")
        return result, self.retrieval_steps
    
    def _process_or(self, terms):
        """Process OR query (union)"""
        self.add_step(f"Processing OR query with terms: {terms}")
        
        # Preprocess all terms
        result = set()
        for term in terms:
            processed_terms = self.preprocessor.preprocess(term)
            if processed_terms:
                processed_term = processed_terms[0]
                posting_list = self.indexer.inverted_index.get(processed_term, set())
                result = result.union(posting_list)
                self.add_step(f"Term '{term}' -> '{processed_term}': {sorted(posting_list) if posting_list else 'empty'}")
        
        self.add_step(f"OR union result: {sorted(result) if result else 'empty'}")
        return result, self.retrieval_steps
    
    def _process_not(self, term):
        """Process NOT query (set difference)"""
        self.add_step(f"Processing NOT query for term: {term}")
        
        # Get all document IDs
        all_docs = set(self.indexer.documents.keys())
        self.add_step(f"All documents: {sorted(all_docs)}")
        
        # Preprocess term
        processed_terms = self.preprocessor.preprocess(term)
        if not processed_terms:
            self.add_step("No terms after preprocessing, returning all documents")
            return all_docs, self.retrieval_steps
        
        processed_term = processed_terms[0]
        posting_list = self.indexer.inverted_index.get(processed_term, set())
        self.add_step(f"Term '{term}' -> '{processed_term}': {sorted(posting_list) if posting_list else 'empty'}")
        
        # Set difference
        result = all_docs.difference(posting_list)
        self.add_step(f"NOT result (all docs - posting list): {sorted(result) if result else 'empty'}")
        
        return result, self.retrieval_steps
    
    def phrase_query(self, phrase):
        """
        Execute phrase query
        Args:
            phrase (str): Phrase query (e.g., "information retrieval")
        Returns:
            tuple: (set of doc_ids, retrieval_steps)
        """
        self.clear_steps()
        self.add_step(f"Original phrase query: \"{phrase}\"")
        
        # Preprocess phrase while keeping positions
        words = phrase.lower().split()
        processed_words = []
        
        for word in words:
            processed = self.preprocessor.preprocess(word)
            if processed:
                processed_words.append(processed[0])
        
        if len(processed_words) < 2:
            self.add_step("Phrase must contain at least 2 terms")
            return set(), self.retrieval_steps
        
        self.add_step(f"Preprocessed phrase terms: {processed_words}")
        
        # Get documents containing first term
        first_term = processed_words[0]
        candidate_docs = self.indexer.positional_index.get(first_term, {}).keys()
        self.add_step(f"Documents containing '{first_term}': {sorted(candidate_docs) if candidate_docs else 'none'}")
        
        result_docs = set()
        
        # Check each candidate document
        for doc_id in candidate_docs:
            if self._check_phrase_in_doc(doc_id, processed_words):
                result_docs.add(doc_id)
        
        self.add_step(f"Documents with exact phrase: {sorted(result_docs) if result_docs else 'none'}")
        return result_docs, self.retrieval_steps
    
    def _check_phrase_in_doc(self, doc_id, terms):
        """
        Check if phrase appears in document with correct positions
        Args:
            doc_id (int): Document ID
            terms (list): List of preprocessed terms
        Returns:
            bool: True if phrase found in document
        """
        # Get positions of first term
        positions = self.indexer.positional_index.get(terms[0], {}).get(doc_id, [])
        
        # For each position of first term
        for start_pos in positions:
            phrase_found = True
            
            # Check if remaining terms appear consecutively
            for i, term in enumerate(terms[1:], start=1):
                expected_pos = start_pos + i
                term_positions = self.indexer.positional_index.get(term, {}).get(doc_id, [])
                
                if expected_pos not in term_positions:
                    phrase_found = False
                    break
            
            if phrase_found:
                self.add_step(f"  Phrase found in doc {doc_id} starting at position {start_pos}")
                return True
        
        return False
    
    def soundex_search(self, query_term):
        """
        Execute Soundex phonetic search
        Args:
            query_term (str): Query term
        Returns:
            tuple: (set of doc_ids, retrieval_steps, similar_terms)
        """
        self.clear_steps()
        self.add_step(f"Original query term: {query_term}")
        
        # Preprocess query term
        processed_terms = self.preprocessor.preprocess(query_term)
        if not processed_terms:
            self.add_step("No terms after preprocessing")
            return set(), self.retrieval_steps, []
        
        processed_term = processed_terms[0]
        self.add_step(f"Preprocessed term: {processed_term}")
        
        # Get Soundex code
        soundex_code = self.soundex_index.get_soundex_code(processed_term)
        self.add_step(f"Soundex code: {soundex_code}")
        
        # Find phonetically similar terms
        similar_terms = self.soundex_index.get_similar_terms(processed_term)
        self.add_step(f"Phonetically similar terms: {similar_terms}")
        
        # Collect all documents containing similar terms
        result_docs = set()
        for term in similar_terms:
            docs = self.indexer.inverted_index.get(term, set())
            result_docs = result_docs.union(docs)
            if docs:
                self.add_step(f"  Term '{term}' found in docs: {sorted(docs)}")
        
        self.add_step(f"Total documents found: {sorted(result_docs) if result_docs else 'none'}")
        
        return result_docs, self.retrieval_steps, similar_terms
    
    def get_document_snippet(self, doc_id, max_length=200):
        """
        Get document snippet for display
        Args:
            doc_id (int): Document ID
            max_length (int): Maximum snippet length
        Returns:
            str: Document snippet
        """
        doc_info = self.indexer.documents.get(doc_id)
        if not doc_info:
            return ""
        
        content = doc_info['content']
        if len(content) <= max_length:
            return content
        
        return content[:max_length] + "..."


# Example usage
if __name__ == "__main__":
    from indexer import Indexer
    
    # Load indexes
    indexer = Indexer()
    indexer.load_indexes('indexes')
    
    # Create retrieval engine
    engine = RetrievalEngine(indexer)
    
    # Test Boolean query
    print("\n=== Boolean Query Test ===")
    results, steps = engine.boolean_retrieval("information AND retrieval")
    print("\n".join(steps))
    print(f"\nResults: {results}")