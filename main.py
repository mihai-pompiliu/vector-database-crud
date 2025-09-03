"""
Main entry point for the Vector Database CRUD application.
"""

import os
import uvicorn
from src.api import app

def main():
    """
    Main function to run the application.
    """
    # Configuration from environment variables
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    
    # Run the API server
    uvicorn.run(
        app,
        host=host,
        port=port
    )

if __name__ == "__main__":
    main()