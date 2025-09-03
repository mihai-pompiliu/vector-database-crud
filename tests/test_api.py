"""
Unit tests for the FastAPI application.
"""

import pytest
from fastapi.testclient import TestClient
import tempfile
import shutil
from src.api import app, db_manager


class TestAPI:
    """Test cases for the FastAPI application."""
    
    @pytest.fixture
    def client(self):
        """Create a test client."""
        return TestClient(app)
    
    @pytest.fixture(autouse=True)
    def setup_test_db(self):
        """Set up a clean database for each test."""
        # Clean up any existing collections
        try:
            collections = db_manager.list_collections()
            for collection in collections:
                db_manager.delete_collection(collection)
        except:
            pass

    def test_health_endpoint(self, client):
        """Test the health endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
    
    def test_create_collection(self, client):
        """Test collection creation endpoint."""
        collection_name = "test_collection"
        # If your API supports metadata, pass it in the request body
        response = client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
    
    def test_create_duplicate_collection(self, client):
        """Test creating a duplicate collection."""
        collection_name = "test_collection"
        # Create first collection
        response = client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        assert response.status_code == 200
        # Try to create duplicate
        response = client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is False
    
    def test_list_collections(self, client):
        """Test listing collections."""
        # Create some collections
        client.post("/collections/collection1", json={"metadata": {"created_by": "test"}})
        client.post("/collections/collection2", json={"metadata": {"created_by": "test"}})
        response = client.get("/collections")
        assert response.status_code == 200
        collections = response.json()
        assert isinstance(collections, list)
        assert "collection1" in collections
        assert "collection2" in collections
    
    def test_get_collection_info(self, client):
        """Test getting collection information."""
        collection_name = "test_collection"
        client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        response = client.get(f"/collections/{collection_name}")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == collection_name
        assert "count" in data
        assert "metadata" in data
    
    def test_insert_document(self, client):
        """Test document insertion."""
        collection_name = "test_collection"
        client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        document_data = {
            "text": "This is a test document.",
            "metadata": {"category": "test"}
        }
        response = client.post(
            f"/collections/{collection_name}/documents",
            json=document_data
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "document_id" in data["data"]
    
    def test_update_document(self, client):
        """Test document update."""
        collection_name = "test_collection"
        client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        # Insert a document first
        document_data = {
            "text": "Original text.",
            "document_id": "test_doc_123"
        }
        client.post(
            f"/collections/{collection_name}/documents",
            json=document_data
        )
        # Update the document
        update_data = {
            "new_text": "Updated text.",
            "new_metadata": {"updated": True}
        }
        response = client.put(
            f"/collections/{collection_name}/documents/test_doc_123",
            json=update_data
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
    
    def test_delete_document(self, client):
        """Test document deletion."""
        collection_name = "test_collection"
        client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        # Insert a document first
        document_data = {
            "text": "Document to delete.",
            "document_id": "test_doc_456"
        }
        client.post(
            f"/collections/{collection_name}/documents",
            json=document_data
        )
        # Delete the document
        response = client.delete(
            f"/collections/{collection_name}/documents/test_doc_456"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
    
    def test_search_documents(self, client):
        """Test document search."""
        collection_name = "test_collection"
        client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        # Insert some documents
        documents = [
            {"text": "Machine learning is amazing.", "metadata": {"topic": "AI"}},
            {"text": "Deep learning uses neural networks.", "metadata": {"topic": "AI"}},
            {"text": "Python is a programming language.", "metadata": {"topic": "Programming"}}
        ]
        for doc in documents:
            client.post(f"/collections/{collection_name}/documents", json=doc)
        # Search for documents
        search_data = {
            "query_text": "artificial intelligence",
            "n_results": 2
        }
        response = client.post(
            f"/collections/{collection_name}/search",
            json=search_data
        )
        assert response.status_code == 200
        results = response.json()
        assert isinstance(results, list)
        assert len(results) <= 2
        for result in results:
            assert "id" in result
            assert "text" in result
            assert "metadata" in result
            assert "distance" in result
    
    def test_delete_collection(self, client):
        """Test collection deletion."""
        collection_name = "test_collection"
        client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        response = client.delete(f"/collections/{collection_name}")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
    
    def test_invalid_collection_operations(self, client):
        """Test operations on non-existent collections."""
        # Try to get info for non-existent collection
        response = client.get("/collections/nonexistent")
        assert response.status_code == 404
        # Try to insert document in non-existent collection
        document_data = {"text": "Test document", "metadata": {"created_by": "test"}}
        response = client.post("/collections/nonexistent/documents", json=document_data)
        assert response.status_code == 500
    
    def test_invalid_document_operations(self, client):
        """Test operations on non-existent documents."""
        collection_name = "test_collection"
        client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        # Try to update non-existent document
        update_data = {"new_text": "Updated text"}
        response = client.put(
            f"/collections/{collection_name}/documents/nonexistent",
            json=update_data
        )
        assert response.status_code == 500
        # Try to delete non-existent document
        response = client.delete(f"/collections/{collection_name}/documents/nonexistent")
        assert response.status_code == 500
    
    def test_invalid_input_validation(self, client):
        """Test API input validation."""
        collection_name = "test_collection"
        client.post(f"/collections/{collection_name}", json={"metadata": {"created_by": "test"}})
        # Try to insert document with empty text
        document_data = {"text": "", "metadata": {"created_by": "test"}}
        response = client.post(
            f"/collections/{collection_name}/documents",
            json=document_data
        )
        assert response.status_code == 400
        # Try to search with empty query
        search_data = {"query_text": "", "n_results": 5}
        response = client.post(
            f"/collections/{collection_name}/search",
            json=search_data
        )
        assert response.status_code == 400