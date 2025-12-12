"""
User Interface Module (Streamlit)
GUI for Search Engine with step-by-step display
"""

import streamlit as st
import os
from indexer import Indexer
from retrieval import RetrievalEngine

# Page configuration
st.set_page_config(
    page_title="IR Search Engine",
    page_icon="🔍",
    layout="wide"
)

# Initialize session state
if 'indexer' not in st.session_state:
    st.session_state.indexer = None
if 'engine' not in st.session_state:
    st.session_state.engine = None

def load_or_build_index():
    """Load existing index or build new one"""
    indexer = Indexer()
    
    # Check if indexes exist
    if os.path.exists('indexes/inverted_index.pkl'):
        indexer.load_indexes('indexes')
        st.success(f"✅ Loaded existing indexes ({indexer.get_stats()['num_documents']} documents)")
    else:
        # Build new indexes
        if os.path.exists('data/corpus'):
            with st.spinner("Building indexes... This may take a moment."):
                indexer.build_indexes('data/corpus')
                indexer.save_indexes('indexes')
            st.success(f"✅ Built new indexes ({indexer.get_stats()['num_documents']} documents)")
        else:
            st.error("❌ No corpus found at 'data/corpus/'. Please add documents.")
            st.stop()
    
    return indexer

def display_results(doc_ids, engine):
    """Display search results"""
    if not doc_ids:
        st.warning("No documents found matching your query.")
        return
    
    st.success(f"Found {len(doc_ids)} document(s)")
    
    # Display each result
    for doc_id in sorted(doc_ids):
        doc_info = engine.indexer.documents[doc_id]
        with st.expander(f"📄 Document {doc_id}: {doc_info['filename']}", expanded=True):
            snippet = engine.get_document_snippet(doc_id, max_length=300)
            st.write(snippet)
            
            # Show full content option
            if st.button(f"Show full content", key=f"show_{doc_id}"):
                st.text_area("Full Content:", doc_info['content'], height=200, key=f"content_{doc_id}")

def main():
    # Title and description
    st.title("🔍 Information Retrieval Search Engine")
    st.markdown("**Search using Boolean queries, Phrase queries, or Soundex phonetic search**")
    
    # Sidebar for index management
    with st.sidebar:
        st.header("⚙️ Index Management")
        
        if st.button("🔄 Load/Build Indexes"):
            st.session_state.indexer = load_or_build_index()
            st.session_state.engine = RetrievalEngine(st.session_state.indexer)
        
        # Show index stats if loaded
        if st.session_state.indexer:
            st.divider()
            st.subheader("📊 Index Statistics")
            stats = st.session_state.indexer.get_stats()
            st.metric("Documents", stats['num_documents'])
            st.metric("Unique Terms", stats['num_unique_terms'])
            st.metric("Avg Doc Length", f"{stats['avg_doc_length']:.1f}")
        
        st.divider()
        st.subheader("ℹ️ Query Help")
        st.markdown("""
        **Boolean Retrieval:**
        - `term1 AND term2`
        - `term1 OR term2`
        - `NOT term1`
        
        **Phrase Query:**
        - Enter phrase in quotes or select model
        
        **Soundex Search:**
        - Finds phonetically similar terms
        """)
    
    # Check if indexes are loaded
    if not st.session_state.indexer or not st.session_state.engine:
        st.info("👈 Click 'Load/Build Indexes' in the sidebar to get started")
        return
    
    engine = st.session_state.engine
    
    # Main search interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        query = st.text_input("🔎 Enter your query:", placeholder="e.g., information AND retrieval")
    
    with col2:
        search_model = st.selectbox(
            "Search Model:",
            ["Boolean Retrieval", "Phrase Query", "Soundex Search"]
        )
    
    # Search button
    if st.button("Search", type="primary", use_container_width=True):
        if not query:
            st.warning("Please enter a query")
            return
        
        # Execute search based on model
        st.divider()
        
        if search_model == "Boolean Retrieval":
            results, steps = engine.boolean_retrieval(query)
            
            # Display step-by-step process
            with st.expander("🔍 Step-by-Step Retrieval Process", expanded=True):
                for i, step in enumerate(steps, 1):
                    st.text(f"{i}. {step}")
            
            st.divider()
            # Display results
            display_results(results, engine)
        
        elif search_model == "Phrase Query":
            # Remove quotes if user added them
            phrase = query.strip('"')
            results, steps = engine.phrase_query(phrase)
            
            # Display step-by-step process
            with st.expander("🔍 Step-by-Step Retrieval Process", expanded=True):
                for i, step in enumerate(steps, 1):
                    st.text(f"{i}. {step}")
            
            st.divider()
            # Display results
            display_results(results, engine)
        
        elif search_model == "Soundex Search":
            results, steps, similar_terms = engine.soundex_search(query)
            
            # Display step-by-step process
            with st.expander("🔍 Step-by-Step Retrieval Process", expanded=True):
                for i, step in enumerate(steps, 1):
                    st.text(f"{i}. {step}")
            
            # Display similar terms
            if similar_terms:
                st.info(f"🎵 Phonetically similar terms: {', '.join(similar_terms)}")
            
            st.divider()
            # Display results
            display_results(results, engine)
    
    # Example queries section
    st.divider()
    with st.expander("💡 Example Queries"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Boolean:**")
            st.code("search AND engine")
            st.code("data OR information")
            st.code("NOT computer")
        
        with col2:
            st.markdown("**Phrase:**")
            st.code("machine learning")
            st.code("information retrieval")
            st.code("search engine")
        
        with col3:
            st.markdown("**Soundex:**")
            st.code("search")
            st.code("computer")
            st.code("retrieve")

if __name__ == "__main__":
    main()