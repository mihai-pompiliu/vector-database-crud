"""
Main entry point for the Vector Database CRUD application.
"""

import os
import sys
from loguru import logger
import uvicorn
from src.api import app

def main():
    """
    Main function to run the application.
    """
    # Configuration from environment variables
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    log_level = os.getenv("LOG_LEVEL", "INFO")
    logger.remove()
    logger.add(sys.stderr, level=log_level)
    # Run the API server
    uvicorn.run(
        app,
        host=host,
        port=port
    )

if __name__ == "__main__":
    main()