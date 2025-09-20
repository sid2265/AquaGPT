import pandas as pd
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentProcessor:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,  # Smaller chunks for better precision
            chunk_overlap=100,
            separators=["\n", " ", ""],
            length_function=len,
        )
    
    def load_excel_files(self):
        """Load and process Excel files with better structure"""
        documents = []
        
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            print(f"Created data directory at {self.data_dir}.")
            return documents
        
        filename = "CentralReport.xlsx"
        file_path = os.path.join(self.data_dir, filename)
        
        if os.path.exists(file_path):
            try:
                documents = self.excel_to_structured_documents(file_path)
                print(f"Processed {filename} with {len(documents)} rows")
            except Exception as e:
                print(f"Error processing {filename}: {str(e)}")
        else:
            print(f"{filename} not found in {self.data_dir}.")
        
        return documents
    
    def chunk_documents(self, documents):
        """Split documents into chunks - but for tabular data, we might not need much splitting"""
        # For tabular data, we might want to keep rows intact
        if all('row' in doc.metadata for doc in documents):
            return documents  # Return as-is for row-based data
        return self.text_splitter.split_documents(documents)
    
    def excel_to_structured_documents(self, excel_path):
        """Convert Excel to documents with labeled data"""
        documents = []
        xl = pd.ExcelFile(excel_path)
        
        for sheet_name in xl.sheet_names:
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            
            # Get column names for context
            columns = df.columns.tolist()
            
            for index, row in df.iterrows():
                # Create meaningful content with labels
                content_parts = []
                for col_idx, (col_name, value) in enumerate(zip(columns, row)):
                    if pd.notna(value):
                        content_parts.append(f"{col_name}: {value}")
                
                if content_parts:  # Only add if there's data
                    content = " | ".join(content_parts)
                    
                    documents.append(Document(
                        page_content=content,
                        metadata={
                            "source": os.path.basename(excel_path),
                            "sheet": sheet_name,
                            "row": index + 2,
                            "columns": str(columns)  # Store column names for reference
                        }
                    ))
        
        return documents