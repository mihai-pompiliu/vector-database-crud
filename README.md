# Vector Database CRUD Operations

A comprehensive Python implementation for CRUD operations on text documents within a vector database using ChromaDB.

## Features

- **Collection Management**: Create and manage document collections
- **Document Operations**: Insert, update, delete, and retrieve text documents
- **Vector Search**: Semantic similarity search using sentence transformers
- **RESTful API**: HTTP endpoints for all database operations
- **Test Suite**: Comprehensive unit tests with pytest
- **Error Handling**: Robust error handling and logging
- **Type Safety**: Full type hints throughout the codebase

## Requirements

- Python 3.8+
- ChromaDB for vector storage
- sentence-transformers for text embeddings
- FastAPI for REST API
- pytest for testing

## Installation

1. Clone the repository:
```bash
git clone https://github.com/gsvsaisupreeth/vector-database-crud.git
cd vector-database-crud
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from src.vector_db_manager import VectorDBManager

# Initialize the database manager
db_manager = VectorDBManager()

# Create a collection
collection_name = "documents"
db_manager.create_collection(collection_name)

# Insert a document
doc_id = db_manager.insert_document(
    collection_name=collection_name,
    text="This is a sample document about machine learning.",
    metadata={"author": "John Doe", "category": "AI"}
)

# Retrieve similar documents
results = db_manager.retrieve_documents(
    collection_name=collection_name,
    query_text="machine learning",
    n_results=5
)

# Update a document
db_manager.update_document(
    collection_name=collection_name,
    document_id=doc_id,
    new_text="Updated document about deep learning.",
    new_metadata={"author": "John Doe", "category": "Deep Learning"}
)

# Delete a document
db_manager.delete_document(collection_name, doc_id)
```

### REST API Usage

1. Start the API server:
```bash
python main.py
```

2. Access the API at `http://localhost:8000`

3. View interactive documentation at `http://localhost:8000/docs`

#### API Endpoints

- `POST /collections/{collection_name}` - Create a collection
- `POST /collections/{collection_name}/documents` - Insert a document
- `PUT /collections/{collection_name}/documents/{document_id}` - Update a document
- `DELETE /collections/{collection_name}/documents/{document_id}` - Delete a document
- `POST /collections/{collection_name}/search` - Search documents

## Testing

Run the test suite:
```bash
pytest tests/ -v
```

Run tests with coverage:
```bash
pytest tests/ --cov=src --cov-report=html
```

## Configuration

The application can be configured through environment variables:

- `CHROMA_PERSIST_DIRECTORY`: Directory for ChromaDB persistence (default: "./chroma_db")
- `EMBEDDING_MODEL`: Sentence transformer model name (default: "all-MiniLM-L6-v2")
- `API_HOST`: API host (default: "0.0.0.0")
- `API_PORT`: API port (default: 8000)

## Architecture

The project follows a modular architecture:

- `VectorDBManager`: Core class handling all database operations
- `Models`: Pydantic models for request/response validation
- `API`: FastAPI routes for REST endpoints
- `Tests`: Comprehensive test suite

## Error Handling

The implementation includes robust error handling for:

- Invalid collection names
- Non-existent documents
- Database connection issues
- Invalid input data
- Embedding generation failures

## Performance Considerations

- Efficient batch operations for large datasets
- Lazy loading of embedding models
- Connection pooling for database operations
- Optimized similarity search algorithms

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details.