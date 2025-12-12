"""
Soundex Algorithm Implementation
Converts words to phonetic codes for phonetically similar term matching
"""

class Soundex:
    def __init__(self):
        """Initialize Soundex encoder with character mappings"""
        # Soundex character mapping
        self.soundex_map = {
            'B': '1', 'F': '1', 'P': '1', 'V': '1',
            'C': '2', 'G': '2', 'J': '2', 'K': '2', 'Q': '2', 'S': '2', 'X': '2', 'Z': '2',
            'D': '3', 'T': '3',
            'L': '4',
            'M': '5', 'N': '5',
            'R': '6'
        }
        
        # Vowels and letters to ignore (except first letter)
        self.ignore = set('AEIOUYWH')
    
    def encode(self, word):
        """
        Encode a word using Soundex algorithm
        Args:
            word (str): Word to encode
        Returns:
            str: 4-character Soundex code
        
        Algorithm:
        1. Keep the first letter
        2. Replace consonants with digits (per mapping)
        3. Remove vowels (A, E, I, O, U, H, W, Y)
        4. Remove duplicate consecutive digits
        5. Pad with zeros or truncate to 4 characters
        """
        if not word:
            return "0000"
        
        # Convert to uppercase
        word = word.upper()
        
        # Keep first letter
        soundex = word[0]
        
        # Process remaining letters
        previous_code = self.soundex_map.get(word[0], '0')
        
        for char in word[1:]:
            # Get code for character
            if char in self.soundex_map:
                code = self.soundex_map[char]
                # Only add if different from previous code (remove duplicates)
                if code != previous_code:
                    soundex += code
                    previous_code = code
            elif char in self.ignore:
                # Reset previous code when encountering vowels/H/W/Y
                previous_code = '0'
        
        # Pad with zeros or truncate to 4 characters
        soundex = soundex[:4].ljust(4, '0')
        
        return soundex
    
    def are_similar(self, word1, word2):
        """
        Check if two words are phonetically similar
        Args:
            word1 (str): First word
            word2 (str): Second word
        Returns:
            bool: True if Soundex codes match
        """
        return self.encode(word1) == self.encode(word2)


class SoundexIndex:
    def __init__(self, indexer):
        """
        Initialize Soundex index from existing inverted index
        Args:
            indexer: Indexer object with inverted_index
        """
        self.soundex = Soundex()
        self.soundex_index = {}  # soundex_code -> list of terms
        self.term_to_soundex = {}  # term -> soundex_code
        self.build_soundex_index(indexer.inverted_index)
    
    def build_soundex_index(self, inverted_index):
        """
        Build Soundex index from inverted index terms
        Args:
            inverted_index (dict): Inverted index
        """
        print("Building Soundex index...")
        
        for term in inverted_index.keys():
            code = self.soundex.encode(term)
            self.term_to_soundex[term] = code
            
            if code not in self.soundex_index:
                self.soundex_index[code] = []
            self.soundex_index[code].append(term)
        
        print(f"Soundex index built with {len(self.soundex_index)} unique codes")
    
    def get_similar_terms(self, query_term):
        """
        Get all terms phonetically similar to query term
        Args:
            query_term (str): Query term
        Returns:
            list: List of phonetically similar terms
        """
        code = self.soundex.encode(query_term)
        return self.soundex_index.get(code, [])
    
    def get_soundex_code(self, term):
        """Get Soundex code for a term"""
        return self.soundex.encode(term)


# Example usage and testing
if __name__ == "__main__":
    soundex = Soundex()
    
    # Test cases
    test_words = [
        ("Robert", "Rupert"),
        ("Smith", "Smythe"),
        ("Johnson", "Jonson"),
        ("search", "serch"),
        ("retrieve", "retrive"),
        ("computer", "compter")
    ]
    
    print("Soundex Encoding Tests:")
    print("-" * 50)
    for word1, word2 in test_words:
        code1 = soundex.encode(word1)
        code2 = soundex.encode(word2)
        similar = "✓ Similar" if code1 == code2 else "✗ Different"
        print(f"{word1:12} -> {code1}  |  {word2:12} -> {code2}  {similar}")