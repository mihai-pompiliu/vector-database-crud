"""
Vector Database Manager for CRUD operations on text documents.

This module provides a comprehensive interface for managing text documents
in a vector database using ChromaDB for storage and sentence-transformers
for text embeddings.
"""

import logging
import uuid
from typing import List, Dict, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path


class VectorDBManager:
    """
    A comprehensive manager for CRUD operations on text documents in a vector database.
    
    This class provides methods for creating collections, inserting, updating,
    deleting, and retrieving text documents using semantic similarity search.
    """
    
    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize the Vector Database Manager.
        
        Args:
            persist_directory: Directory path for ChromaDB persistence
            embedding_model: Name of the sentence transformer model to use
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Initialize embedding model
        self.embedding_model_name = embedding_model
        self._embedding_model = None
        
        # Set up logging
        self.logger = logging.getLogger(__name__)
        
    @property
    def embedding_model(self) -> SentenceTransformer:
        """Lazy loading of the embedding model."""
        if self._embedding_model is None:
            self.logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model
    
    def _generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding vector for the given text.
        
        Args:
            text: Input text to embed
            
        Returns:
            List of float values representing the text embedding
            
        Raises:
            ValueError: If text is empty or embedding generation fails
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
            
        try:
            embedding = self.embedding_model.encode(text)
            return embedding.tolist()
        except Exception as e:
            self.logger.error(f"Failed to generate embedding: {e}")
            raise ValueError(f"Failed to generate embedding: {e}")
    
    def create_collection(
        self,
        collection_name: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Create a new collection in the vector database.
        
        Args:
            collection_name: Name of the collection to create
            metadata: Optional metadata for the collection
            
        Returns:
            True if collection was created successfully
            
        Raises:
            ValueError: If collection name is invalid
            RuntimeError: If collection creation fails
        """
        if not collection_name or not collection_name.strip():
            raise ValueError("Collection name cannot be empty")
            
        # Sanitize collection name
        collection_name = collection_name.strip().lower()
        
        try:
            # Check if collection already exists
            existing_collections = [col.name for col in self.client.list_collections()]
            if collection_name in existing_collections:
                self.logger.warning(f"Collection '{collection_name}' already exists")
                return False
            
            # Create the collection
            self.client.create_collection(
                name=collection_name,
                metadata=metadata or {}
            )
            
            self.logger.info(f"Created collection: {collection_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to create collection '{collection_name}': {e}")
            raise RuntimeError(f"Failed to create collection: {e}")
    
    def insert_document(
        self,
        collection_name: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        document_id: Optional[str] = None
    ) -> str:
        """
        Insert a new document into the specified collection.
        
        Args:
            collection_name: Name of the target collection
            text: Text content of the document
            metadata: Optional metadata for the document
            document_id: Optional custom document ID
            
        Returns:
            Document ID of the inserted document
            
        Raises:
            ValueError: If input parameters are invalid
            RuntimeError: If document insertion fails
        """
        if not collection_name or not text:
            raise ValueError("Collection name and text cannot be empty")
        
        # Generate document ID if not provided
        if document_id is None:
            document_id = str(uuid.uuid4())
        
        try:
            # Get the collection
            collection = self.client.get_collection(collection_name)
            
            # Generate embedding
            embedding = self._generate_embedding(text)
            
            # Insert the document
            collection.add(
                ids=[document_id],
                embeddings=[embedding],
                documents=[text],
                metadatas=[metadata or {}]
            )
            
            self.logger.info(f"Inserted document {document_id} into collection {collection_name}")
            return document_id
            
        except Exception as e:
            self.logger.error(f"Failed to insert document: {e}")
            raise RuntimeError(f"Failed to insert document: {e}")
    
    def update_document(
        self,
        collection_name: str,
        document_id: str,
        new_text: Optional[str] = None,
        new_metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Update an existing document in the collection.
        
        Args:
            collection_name: Name of the target collection
            document_id: ID of the document to update
            new_text: New text content (optional)
            new_metadata: New metadata (optional)
            
        Returns:
            True if document was updated successfully
            
        Raises:
            ValueError: If input parameters are invalid
            RuntimeError: If document update fails
        """
        if not collection_name or not document_id:
            raise ValueError("Collection name and document ID cannot be empty")
        
        if new_text is None and new_metadata is None:
            raise ValueError("At least one of new_text or new_metadata must be provided")
        
        try:
            # Get the collection
            collection = self.client.get_collection(collection_name)
            
            # Check if document exists
            try:
                existing = collection.get(ids=[document_id])
                if not existing['ids']:
                    raise ValueError(f"Document {document_id} not found")
            except Exception:
                raise ValueError(f"Document {document_id} not found")
            
            # Prepare update data
            update_data = {"ids": [document_id]}
            
            if new_text is not None:
                # Generate new embedding
                embedding = self._generate_embedding(new_text)
                update_data["embeddings"] = [embedding]
                update_data["documents"] = [new_text]
            
            if new_metadata is not None:
                update_data["metadatas"] = [new_metadata]
            
            # Update the document
            collection.update(**update_data)
            
            self.logger.info(f"Updated document {document_id} in collection {collection_name}")
            return True
            
        except ValueError:
            raise
        except Exception as e:
            self.logger.error(f"Failed to update document: {e}")
            raise RuntimeError(f"Failed to update document: {e}")
    
    def delete_document(self, collection_name: str, document_id: str) -> bool:
        """
        Delete a document from the collection.
        
        Args:
            collection_name: Name of the target collection
            document_id: ID of the document to delete
            
        Returns:
            True if document was deleted successfully
            
        Raises:
            ValueError: If input parameters are invalid
            RuntimeError: If document deletion fails
        """
        if not collection_name or not document_id:
            raise ValueError("Collection name and document ID cannot be empty")
        
        try:
            # Get the collection
            collection = self.client.get_collection(collection_name)
            
            # Check if document exists
            try:
                existing = collection.get(ids=[document_id])
                if not existing['ids']:
                    raise ValueError(f"Document {document_id} not found")
            except Exception:
                raise ValueError(f"Document {document_id} not found")
            
            # Delete the document
            collection.delete(ids=[document_id])
            
            self.logger.info(f"Deleted document {document_id} from collection {collection_name}")
            return True
            
        except ValueError:
            raise
        except Exception as e:
            self.logger.error(f"Failed to delete document: {e}")
            raise RuntimeError(f"Failed to delete document: {e}")
    
    def retrieve_documents(
        self,
        collection_name: str,
        query_text: str,
        n_results: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top N most relevant documents based on similarity search.
        
        Args:
            collection_name: Name of the target collection
            query_text: Text query for similarity search
            n_results: Number of results to return
            metadata_filter: Optional metadata filter for results
            
        Returns:
            List of dictionaries containing document information
            
        Raises:
            ValueError: If input parameters are invalid
            RuntimeError: If document retrieval fails
        """
        if not collection_name or not query_text:
            raise ValueError("Collection name and query text cannot be empty")
        
        if n_results <= 0:
            raise ValueError("n_results must be positive")
        
        try:
            # Get the collection
            collection = self.client.get_collection(collection_name)
            
            # Generate query embedding
            query_embedding = self._generate_embedding(query_text)
            
            # Perform similarity search
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, collection.count()),
                where=metadata_filter
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    'id': results['ids'][0][i],
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                })
            
            self.logger.info(f"Retrieved {len(formatted_results)} documents from collection {collection_name}")
            return formatted_results
            
        except Exception as e:
            self.logger.error(f"Failed to retrieve documents: {e}")
            raise RuntimeError(f"Failed to retrieve documents: {e}")
    
    def list_collections(self) -> List[str]:
        """
        List all available collections.
        
        Returns:
            List of collection names
        """
        try:
            collections = self.client.list_collections()
            return [col.name for col in collections]
        except Exception as e:
            self.logger.error(f"Failed to list collections: {e}")
            raise RuntimeError(f"Failed to list collections: {e}")
    
    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        """
        Get information about a specific collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Dictionary containing collection information
            
        Raises:
            ValueError: If collection name is invalid
            RuntimeError: If operation fails
        """
        if not collection_name:
            raise ValueError("Collection name cannot be empty")
        
        try:
            collection = self.client.get_collection(collection_name)
            return {
                'name': collection.name,
                'count': collection.count(),
                'metadata': collection.metadata
            }
        except Exception as e:
            self.logger.error(f"Failed to get collection info: {e}")
            raise RuntimeError(f"Failed to get collection info: {e}")
    
    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete a collection and all its documents.
        
        Args:
            collection_name: Name of the collection to delete
            
        Returns:
            True if collection was deleted successfully
            
        Raises:
            ValueError: If collection name is invalid
            RuntimeError: If operation fails
        """
        if not collection_name:
            raise ValueError("Collection name cannot be empty")
        
        try:
            self.client.delete_collection(collection_name)
            self.logger.info(f"Deleted collection: {collection_name}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete collection: {e}")
            raise RuntimeError(f"Failed to delete collection: {e}")