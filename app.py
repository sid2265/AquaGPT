from flask import Flask, request, jsonify
from flask_cors import CORS
from document_processor import DocumentProcessor
from embeddings import EmbeddingManager
from rag_pipeline import RAGPipeline
import os

app = Flask(__name__)
CORS(app)

# Initialize components
document_processor = DocumentProcessor()
embedding_manager = EmbeddingManager()
rag_pipeline = None

def initialize_system():
    """Initialize the RAG system by processing documents"""
    global rag_pipeline
    
    # Try to load existing vectorstore
    vectorstore = embedding_manager.load_vectorstore()
    
    # If no vectorstore exists or we want to refresh, process documents
    if not vectorstore:
        print("Processing documents...")
        documents = document_processor.load_excel_files()
        if documents:
            chunks = document_processor.chunk_documents(documents)
            vectorstore = embedding_manager.create_vectorstore(chunks)
            print(f"Created vectorstore with {len(chunks)} chunks")
        else:
            print("No documents found to process")
            return False
    
    # Initialize RAG pipeline
    rag_pipeline = RAGPipeline(vectorstore)
    print("RAG pipeline initialized successfully")
    return True

@app.route('/api/query', methods=['POST'])
def handle_query():
    """Handle user queries"""
    if not rag_pipeline:
        return jsonify({"error": "System not initialized. Please add Excel files to the data folder and restart."}), 503
    
    data = request.json
    question = data.get('question', '')
    
    if not question:
        return jsonify({"error": "No question provided"}), 400
    
    try:
        result = rag_pipeline.query(question)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Error processing query: {str(e)}"}), 500

@app.route('/api/status', methods=['GET'])
def get_status():
    """Get system status"""
    status = {
        "initialized": rag_pipeline is not None,
        "data_directory": document_processor.data_dir,
        "vectorstore_exists": os.path.exists(embedding_manager.persist_directory)
    }
    return jsonify(status)

@app.route('/api/reload', methods=['POST'])
def reload_data():
    """Reload data from Excel files"""
    global rag_pipeline
    try:
        # Process documents again
        documents = document_processor.load_excel_files()
        if documents:
            chunks = document_processor.chunk_documents(documents)
            vectorstore = embedding_manager.create_vectorstore(chunks)
            rag_pipeline = RAGPipeline(vectorstore)
            return jsonify({"message": f"Data reloaded successfully with {len(chunks)} chunks"})
        else:
            return jsonify({"error": "No documents found to process"}), 400
    except Exception as e:
        return jsonify({"error": f"Error reloading data: {str(e)}"}), 500

if __name__ == '__main__':
    # Initialize the system on startup
    initialize_system()
    app.run(debug=True, port=5000)