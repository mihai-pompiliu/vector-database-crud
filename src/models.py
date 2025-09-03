"""
Pydantic models for API request and response validation.
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class DocumentInsertRequest(BaseModel):
    """
    Request model for document insertion.
    """
    text: str = Field(..., description="Text content of the document")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Optional metadata")
    document_id: Optional[str] = Field(None, description="Optional custom document ID")


class DocumentUpdateRequest(BaseModel):
    """
    Request model for document updates.
    """
    new_text: Optional[str] = Field(None, description="New text content")
    new_metadata: Optional[Dict[str, Any]] = Field(None, description="New metadata")


class DocumentSearchRequest(BaseModel):
    """
    Request model for document search.
    """
    query_text: str = Field(..., description="Text query for similarity search")
    n_results: int = Field(10, description="Number of results to return", ge=1, le=100)
    metadata_filter: Optional[Dict[str, Any]] = Field(None, description="Optional metadata filter")


class DocumentResponse(BaseModel):
    """
    Response model for document data.
    """
    id: str = Field(..., description="Document ID")
    text: str = Field(..., description="Document text content")
    metadata: Dict[str, Any] = Field(..., description="Document metadata")
    distance: Optional[float] = Field(None, description="Similarity distance (for search results)")


class CollectionCreateRequest(BaseModel):
    """
    Request model for collection creation.
    """
    metadata: Optional[Dict[str, Any]] = Field(None, description="Optional collection metadata")


class CollectionInfoResponse(BaseModel):
    """
    Response model for collection information.
    """
    name: str = Field(..., description="Collection name")
    count: int = Field(..., description="Number of documents in collection")
    metadata: Dict[str, Any] = Field(..., description="Collection metadata")


class StatusResponse(BaseModel):
    """
    Response model for operation status.
    """
    success: bool = Field(..., description="Operation success status")
    message: str = Field(..., description="Status message")
    data: Optional[Any] = Field(None, description="Optional response data")


class ErrorResponse(BaseModel):
    """
    Response model for errors.
    """
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")