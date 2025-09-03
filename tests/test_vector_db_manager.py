"""
Unit tests for VectorDBManager class.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from src.vector_db_manager import VectorDBManager


class TestVectorDBManager:
    """Test cases for VectorDBManager."""
    
    @pytest.fixture
    def temp_db_manager(self):
        """Create a temporary VectorDBManager instance for testing."""
        temp_dir = tempfile.mkdtemp()
        manager = VectorDBManager(persist_directory=temp_dir)
        yield manager
        # Attempt to close the client if possible
        if hasattr(manager.client, 'close'):
            try:
                manager.client.close()
            except Exception:
                pass
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_collection(self, temp_db_manager):
        """Create a sample collection for testing."""
        collection_name = "test_collection"
        temp_db_manager.create_collection(collection_name, {"created_by": "test"})
        return collection_name
    
    def test_create_collection_success(self, temp_db_manager):
        """Test successful collection creation."""
        collection_name = "test_collection"
        result = temp_db_manager.create_collection(collection_name, {"created_by": "test"})
        assert result is True
        # Check if collection exists
        collections = temp_db_manager.list_collections()
        assert collection_name in collections
    
    def test_create_collection_duplicate(self, temp_db_manager):
        """Test creating a duplicate collection."""
        collection_name = "test_collection"
        temp_db_manager.create_collection(collection_name, {"created_by": "test"})
        # Try to create the same collection again
        result = temp_db_manager.create_collection(collection_name, {"created_by": "test"})
        assert result is False
    
    def test_create_collection_invalid_name(self, temp_db_manager):
        """Test creating a collection with invalid name."""
        with pytest.raises(ValueError):
            temp_db_manager.create_collection("")
        
        with pytest.raises(ValueError):
            temp_db_manager.create_collection("   ")
    
    def test_insert_document_success(self, temp_db_manager, sample_collection):
        """Test successful document insertion."""
        text = "This is a test document about machine learning."
        metadata = {"category": "AI", "author": "Test User"}
        
        doc_id = temp_db_manager.insert_document(
            collection_name=sample_collection,
            text=text,
            metadata=metadata
        )
        
        assert doc_id is not None
        assert len(doc_id) > 0
    
    def test_insert_document_custom_id(self, temp_db_manager, sample_collection):
        """Test document insertion with custom ID."""
        text = "Test document with custom ID."
        custom_id = "custom_doc_123"
        doc_id = temp_db_manager.insert_document(
            collection_name=sample_collection,
            text=text,
            document_id=custom_id,
            metadata={"created_by": "test"}
        )
        assert doc_id == custom_id
    
    def test_insert_document_invalid_input(self, temp_db_manager, sample_collection):
        """Test document insertion with invalid input."""
        with pytest.raises(ValueError):
            temp_db_manager.insert_document(sample_collection, "")
        
        with pytest.raises(ValueError):
            temp_db_manager.insert_document("", "test text")
    
    def test_update_document_success(self, temp_db_manager, sample_collection):
        """Test successful document update."""
        # Insert a document first
        original_text = "Original document text."
        doc_id = temp_db_manager.insert_document(sample_collection, original_text, metadata={"created_by": "test"})
        # Update the document
        new_text = "Updated document text."
        new_metadata = {"updated": True}
        result = temp_db_manager.update_document(
            collection_name=sample_collection,
            document_id=doc_id,
            new_text=new_text,
            new_metadata=new_metadata
        )
        assert result is True
    
    def test_update_document_nonexistent(self, temp_db_manager, sample_collection):
        """Test updating a non-existent document."""
        with pytest.raises(ValueError):
            temp_db_manager.update_document(
                collection_name=sample_collection,
                document_id="nonexistent_id",
                new_text="New text"
            )
    
    def test_update_document_invalid_input(self, temp_db_manager, sample_collection):
        """Test document update with invalid input."""
        with pytest.raises(ValueError):
            temp_db_manager.update_document("", "doc_id", new_text="text")
        
        with pytest.raises(ValueError):
            temp_db_manager.update_document(sample_collection, "", new_text="text")
        
        with pytest.raises(ValueError):
            temp_db_manager.update_document(sample_collection, "doc_id")
    
    def test_delete_document_success(self, temp_db_manager, sample_collection):
        """Test successful document deletion."""
        # Insert a document first
        text = "Document to be deleted."
        doc_id = temp_db_manager.insert_document(sample_collection, text, metadata={"created_by": "test"})
        # Delete the document
        result = temp_db_manager.delete_document(sample_collection, doc_id)
        assert result is True
    
    def test_delete_document_nonexistent(self, temp_db_manager, sample_collection):
        """Test deleting a non-existent document."""
        with pytest.raises(ValueError):
            temp_db_manager.delete_document(sample_collection, "nonexistent_id")
    
    def test_delete_document_invalid_input(self, temp_db_manager, sample_collection):
        """Test document deletion with invalid input."""
        with pytest.raises(ValueError):
            temp_db_manager.delete_document("", "doc_id")
        
        with pytest.raises(ValueError):
            temp_db_manager.delete_document(sample_collection, "")
    
    def test_retrieve_documents_success(self, temp_db_manager, sample_collection):
        """Test successful document retrieval."""
        # Insert some documents
        documents = [
            "Machine learning is a subset of artificial intelligence.",
            "Deep learning uses neural networks with multiple layers.",
            "Natural language processing deals with human language.",
            "Computer vision mimics human visual perception."
        ]
        for doc in documents:
            temp_db_manager.insert_document(sample_collection, doc, metadata={"created_by": "test"})
        # Search for documents
        results = temp_db_manager.retrieve_documents(
            collection_name=sample_collection,
            query_text="artificial intelligence",
            n_results=2
        )
        assert len(results) <= 2
        assert all(isinstance(result, dict) for result in results)
        assert all('id' in result and 'text' in result for result in results)
    
    def test_retrieve_documents_invalid_input(self, temp_db_manager, sample_collection):
        """Test document retrieval with invalid input."""
        with pytest.raises(ValueError):
            temp_db_manager.retrieve_documents("", "query")
        
        with pytest.raises(ValueError):
            temp_db_manager.retrieve_documents(sample_collection, "")
        
        with pytest.raises(ValueError):
            temp_db_manager.retrieve_documents(sample_collection, "query", n_results=0)
    
    def test_list_collections(self, temp_db_manager):
        """Test listing collections."""
        # Initially no collections
        collections = temp_db_manager.list_collections()
        assert isinstance(collections, list)
        # Create some collections
        temp_db_manager.create_collection("collection1", {"created_by": "test"})
        temp_db_manager.create_collection("collection2", {"created_by": "test"})
        collections = temp_db_manager.list_collections()
        assert "collection1" in collections
        assert "collection2" in collections
    
    def test_get_collection_info(self, temp_db_manager, sample_collection):
        """Test getting collection information."""
        info = temp_db_manager.get_collection_info(sample_collection)
        
        assert isinstance(info, dict)
        assert 'name' in info
        assert 'count' in info
        assert 'metadata' in info
        assert info['name'] == sample_collection
    
    def test_get_collection_info_invalid(self, temp_db_manager):
        """Test getting info for invalid collection."""
        with pytest.raises(ValueError):
            temp_db_manager.get_collection_info("")
    
    def test_delete_collection_success(self, temp_db_manager, sample_collection):
        """Test successful collection deletion."""
        result = temp_db_manager.delete_collection(sample_collection)
        assert result is True
        
        # Check that collection no longer exists
        collections = temp_db_manager.list_collections()
        assert sample_collection not in collections
    
    def test_delete_collection_invalid(self, temp_db_manager):
        """Test deleting collection with invalid name."""
        with pytest.raises(ValueError):
            temp_db_manager.delete_collection("")
    
    def test_embedding_generation(self, temp_db_manager):
        """Test embedding generation."""
        text = "This is a test sentence."
        embedding = temp_db_manager._generate_embedding(text)
        
        assert isinstance(embedding, list)
        assert len(embedding) > 0
        assert all(isinstance(val, float) for val in embedding)
    
    def test_embedding_generation_empty_text(self, temp_db_manager):
        """Test embedding generation with empty text."""
        with pytest.raises(ValueError):
            temp_db_manager._generate_embedding("")
        
        with pytest.raises(ValueError):
            temp_db_manager._generate_embedding("   ")