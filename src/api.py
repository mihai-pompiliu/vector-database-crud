"""
FastAPI REST API for vector database operations.
"""

import logging
from typing import List
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .vector_db_manager import VectorDBManager
from .models import (
    DocumentInsertRequest,
    DocumentUpdateRequest,
    DocumentSearchRequest,
    DocumentResponse,
    CollectionCreateRequest,
    CollectionInfoResponse,
    StatusResponse,
    ErrorResponse
)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Vector Database CRUD API",
    description="RESTful API for CRUD operations on text documents in a vector database",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize database manager
db_manager = VectorDBManager()


@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle ValueError exceptions."""
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=ErrorResponse(error="Invalid input", detail=str(exc)).dict()
    )


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request, exc):
    """Handle RuntimeError exceptions."""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(error="Internal server error", detail=str(exc)).dict()
    )


@app.get("/", response_model=StatusResponse)
async def root():
    """Root endpoint for API health check."""
    return StatusResponse(success=True, message="Vector Database CRUD API is running")


@app.get("/collections", response_model=List[str])
async def list_collections():
    """List all available collections."""
    try:
        collections = db_manager.list_collections()
        return collections
    except Exception as e:
        logger.error(f"Failed to list collections: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/collections/{collection_name}", response_model=StatusResponse)
async def create_collection(
    collection_name: str,
    request: CollectionCreateRequest = CollectionCreateRequest()
):
    """Create a new collection."""
    try:
        success = db_manager.create_collection(collection_name, request.metadata)
        if success:
            return StatusResponse(
                success=True,
                message=f"Collection '{collection_name}' created successfully"
            )
        else:
            return StatusResponse(
                success=False,
                message=f"Collection '{collection_name}' already exists"
            )
    except Exception as e:
        logger.error(f"Failed to create collection: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/collections/{collection_name}", response_model=CollectionInfoResponse)
async def get_collection_info(collection_name: str):
    """Get information about a specific collection."""
    try:
        info = db_manager.get_collection_info(collection_name)
        return CollectionInfoResponse(**info)
    except Exception as e:
        logger.error(f"Failed to get collection info: {e}")
        raise HTTPException(status_code=404, detail=str(e))


@app.delete("/collections/{collection_name}", response_model=StatusResponse)
async def delete_collection(collection_name: str):
    """Delete a collection and all its documents."""
    try:
        success = db_manager.delete_collection(collection_name)
        return StatusResponse(
            success=success,
            message=f"Collection '{collection_name}' deleted successfully"
        )
    except Exception as e:
        logger.error(f"Failed to delete collection: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/collections/{collection_name}/documents", response_model=StatusResponse)
async def insert_document(collection_name: str, request: DocumentInsertRequest):
    """Insert a new document into the specified collection."""
    try:
        document_id = db_manager.insert_document(
            collection_name=collection_name,
            text=request.text,
            metadata=request.metadata,
            document_id=request.document_id
        )
        return StatusResponse(
            success=True,
            message="Document inserted successfully",
            data={"document_id": document_id}
        )
    except Exception as e:
        logger.error(f"Failed to insert document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/collections/{collection_name}/documents/{document_id}", response_model=StatusResponse)
async def update_document(
    collection_name: str,
    document_id: str,
    request: DocumentUpdateRequest
):
    """Update an existing document."""
    try:
        success = db_manager.update_document(
            collection_name=collection_name,
            document_id=document_id,
            new_text=request.new_text,
            new_metadata=request.new_metadata
        )
        return StatusResponse(
            success=success,
            message="Document updated successfully"
        )
    except Exception as e:
        logger.error(f"Failed to update document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/collections/{collection_name}/documents/{document_id}", response_model=StatusResponse)
async def delete_document(collection_name: str, document_id: str):
    """Delete a document from the collection."""
    try:
        success = db_manager.delete_document(collection_name, document_id)
        return StatusResponse(
            success=success,
            message="Document deleted successfully"
        )
    except Exception as e:
        logger.error(f"Failed to delete document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/collections/{collection_name}/search", response_model=List[DocumentResponse])
async def search_documents(collection_name: str, request: DocumentSearchRequest):
    """Search for documents using similarity search."""
    try:
        results = db_manager.retrieve_documents(
            collection_name=collection_name,
            query_text=request.query_text,
            n_results=request.n_results,
            metadata_filter=request.metadata_filter
        )
        return [DocumentResponse(**result) for result in results]
    except Exception as e:
        logger.error(f"Failed to search documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))