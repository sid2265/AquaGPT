import requests
import json
from requests.exceptions import ConnectionError, RequestException, Timeout
import time
import re
import pandas as pd
from typing import List, Dict, Any

class RAGPipeline:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.ollama_url = "http://localhost:11434/api/generate"
        
        # Structured prompt with clear output format
        self.prompt_template = """ANALYZE GROUNDWATER DATA FOR ANY DISTRICT IN INDIA

CONTEXT DATA:
{context}

USER QUESTION: {question}

CRITICAL ANALYSIS INSTRUCTIONS:
1. EXAMINE the data structure: Typically "CODE STATE DISTRICT NUMERICAL_VALUES"
2. IDENTIFY all districts and their corresponding numerical values
3. For EACH district found, extract these metrics in order:
   - Groundwater level/depth (usually first value)
   - Extraction rate 
   - Recharge rate
   - Quality parameters
   - Other hydrological metrics
4. COMPARE districts if multiple are present
5. PROVIDE SPECIFIC NUMERICAL VALUES in response

REQUIRED RESPONSE FORMAT:
---
DISTRICT ANALYSIS:
[District 1 Name], [State Name]:
- Metric 1: [value] (interpretation)
- Metric 2: [value] (interpretation)
- Metric 3: [value] (interpretation)

[District 2 Name], [State Name]:
- Metric 1: [value] (interpretation)
- Metric 2: [value] (interpretation)

SUMMARY:
[2-3 sentence interpretation comparing districts and overall groundwater situation]
---

IMPORTANT: If specific district is asked but not found, list similar available districts.
DO NOT say "I don't see data" - always work with available data.

ANALYSIS:"""
    
    def is_ollama_running(self):
        """Check if Ollama server is running"""
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=10)
            return response.status_code == 200
        except:
            return False
    
    def check_model_status(self):
        """Check if the phi3 model is loaded and ready"""
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get("models", [])
                return any(model.get("name", "").startswith("phi3") for model in models)
            return False
        except:
            return False
    
    def parse_location_data(self, content: str) -> Dict[str, Any]:
        """Parse location data from content with improved pattern matching"""
        patterns = [
            r"(\d+)\s+([A-Z][A-Za-z\s]+?)\s+([A-Z][A-Za-z\s]+?)(?=\s+-?\d|$)",
            r"(\d+)\s+([A-Z][A-Za-z\s]+)\s+([A-Z][A-Za-z\s]+)\s+([\d\.\s\-]+)",
            r"([A-Z][A-Za-z\s]+)\s+([A-Z][A-Za-z\s]+)\s+([\d\.\s\-]+)"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content)
            if match:
                if len(match.groups()) >= 3:
                    code = match.group(1) if match.group(1).isdigit() else "N/A"
                    state = match.group(2).strip()
                    district = match.group(3).strip()
                    
                    # Extract all numerical values
                    numbers = re.findall(r"-?\d+\.\d+|-?\d+", content)
                    numbers = [float(num) for num in numbers if abs(float(num)) < 10000]  # Filter reasonable values
                    
                    return {
                        'code': code,
                        'state': state,
                        'district': district,
                        'numbers': numbers,
                        'content': content
                    }
        
        return None
    
    def structure_context_data(self, results) -> tuple:
        """Create highly structured context data"""
        structured_data = []
        source_documents = []
        all_locations = []
        
        for doc in results:
            if hasattr(doc, 'page_content'):
                content = doc.page_content
                parsed_data = self.parse_location_data(content)
                
                if parsed_data:
                    # Create structured entry
                    structured_entry = (
                        f"LOCATION: {parsed_data['district']}, {parsed_data['state']} "
                        f"(Code: {parsed_data['code']})\n"
                        f"VALUES: {', '.join(map(str, parsed_data['numbers'][:8]))}"
                    )
                    structured_data.append(structured_entry)
                    
                    all_locations.append({
                        'state': parsed_data['state'],
                        'district': parsed_data['district'],
                        'values': parsed_data['numbers']
                    })
                
                source_documents.append({
                    "source": doc.metadata.get("source", "Unknown"),
                    "sheet": doc.metadata.get("sheet", "Unknown"),
                    "row": doc.metadata.get("row", "Unknown"),
                    "content": content[:150] + "..." if len(content) > 150 else content,
                    "state": parsed_data['state'] if parsed_data else "Unknown",
                    "district": parsed_data['district'] if parsed_data else "Unknown"
                })
        
        # Add summary of available data
        if all_locations:
            location_summary = "\nAVAILABLE DISTRICTS DATA:\n"
            for loc in all_locations:
                location_summary += f"- {loc['district']}, {loc['state']}: {len(loc['values'])} metrics\n"
            structured_data.append(location_summary)
        
        return structured_data, source_documents, all_locations
    
    def query_ollama(self, prompt: str, max_retries: int = 2) -> str:
        """Query Ollama with optimized settings"""
        if not self.is_ollama_running():
            return "Error: Ollama is not running. Please start it with 'ollama serve'"
        
        if not self.check_model_status():
            return "Error: phi3 model not loaded. Please run 'ollama pull phi3'"
        
        payload = {
            "model": "phi3",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,  # Lower temperature for more deterministic responses
                "top_p": 0.8,
                "num_predict": 400,  # Increased for detailed analysis
                "top_k": 30,
                "repeat_penalty": 1.1
            }
        }
        
        for attempt in range(max_retries):
            try:
                response = requests.post(self.ollama_url, json=payload, timeout=180)
                response.raise_for_status()
                result = response.json()
                return result.get("response", "No response received").strip()
                
            except Timeout:
                if attempt < max_retries - 1:
                    time.sleep(5)
                else:
                    return "Error: Ollama response timeout."
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(3)
                    continue
                return f"Error: {str(e)}"
        
        return "Failed after multiple attempts"
    
    def generate_structured_fallback(self, locations_data: List[Dict], question: str) -> str:
        """Generate highly structured fallback response"""
        if not locations_data:
            return "No groundwater data found for any district."
        
        response = "DISTRICT ANALYSIS:\n\n"
        
        for loc in locations_data:
            response += f"{loc['district']}, {loc['state']}:\n"
            if loc['values']:
                metrics = [
                    "Groundwater Level",
                    "Extraction Rate", 
                    "Recharge Rate",
                    "Quality Parameter",
                    "Storage Capacity",
                    "Usage Percentage"
                ]
                
                for i, value in enumerate(loc['values'][:6]):
                    metric_name = metrics[i] if i < len(metrics) else f"Metric {i+1}"
                    interpretation = self.interpret_metric(metric_name, value)
                    response += f"- {metric_name}: {value} ({interpretation})\n"
            response += "\n"
        
        response += "SUMMARY:\n"
        response += "Based on the available groundwater data, the districts show varying hydrological characteristics. "
        response += "Values typically represent depth to water table (in meters), extraction volumes, recharge rates, "
        response += "and quality indices. Lower groundwater levels may indicate higher extraction or lower recharge rates.\n"
        
        # Check if specific location was requested
        question_lower = question.lower()
        mentioned_districts = []
        for loc in locations_data:
            if loc['district'].lower() in question_lower or loc['state'].lower() in question_lower:
                mentioned_districts.append(f"{loc['district']}, {loc['state']}")
        
        if mentioned_districts:
            response += f"\nNote: Your query mentioned {', '.join(mentioned_districts)} - data shown above."
        else:
            response += f"\nNote: Showing available data for {len(locations_data)} districts."
        
        return response
    
    def interpret_metric(self, metric_name: str, value: float) -> str:
        """Provide interpretation for common metrics"""
        interpretations = {
            "Groundwater Level": f"{'Deep' if value > 20 else 'Moderate' if value > 10 else 'Shallow'} water table",
            "Extraction Rate": f"{'High' if value > 500 else 'Moderate' if value > 200 else 'Low'} extraction",
            "Recharge Rate": f"{'Good' if value > 300 else 'Moderate' if value > 150 else 'Low'} recharge",
            "Quality Parameter": f"{'Good' if value < 1 else 'Moderate' if value < 3 else 'Poor'} water quality"
        }
        return interpretations.get(metric_name, "hydrological metric")
    
    def query(self, question: str) -> Dict[str, Any]:
        """Main query method with structured response handling"""
        try:
            # Get more context for better analysis
            results = self.vectorstore.similarity_search(question, k=10)
            
            # Create highly structured context
            structured_context, source_documents, locations_data = self.structure_context_data(results)
            
            if not structured_context:
                return {
                    "answer": "No structured groundwater data found in the documents.",
                    "source_documents": source_documents,
                    "locations_found": []
                }
            
            # Format context for prompt
            context_str = "\n".join(structured_context)
            prompt = self.prompt_template.format(context=context_str, question=question)
            
            # Get LLM response
            answer = self.query_ollama(prompt)
            
            # If response is ambiguous or doesn't follow format, use structured fallback
            if (not answer.strip() or 
                "no data" in answer.lower() or 
                "not found" in answer.lower() or
                not any(char in answer for char in ['-', ':', '\n']) or  # Check for structure
                len(answer.split('\n')) < 5):  # Check for sufficient detail
                
                print("LLM response ambiguous, using structured fallback...")
                answer = self.generate_structured_fallback(locations_data, question)
            
            # Extract unique locations for metadata
            unique_locations = set()
            for doc in source_documents:
                if doc['state'] != 'Unknown' and doc['district'] != 'Unknown':
                    unique_locations.add(f"{doc['district']}, {doc['state']}")
            
            return {
                "answer": answer,
                "source_documents": source_documents,
                "locations_found": list(unique_locations),
                "total_locations": len(unique_locations)
            }
            
        except Exception as e:
            error_msg = f"Error processing query: {str(e)}"
            print(f"ERROR: {error_msg}")
            return {
                "answer": error_msg,
                "source_documents": [],
                "locations_found": [],
                "total_locations": 0
            }


# Enhanced simple query function
def structured_location_query(vectorstore, question):
    """Direct structured query without LLM ambiguity"""
    try:
        results = vectorstore.similarity_search(question, k=8)
        
        locations_data = []
        for doc in results:
            if hasattr(doc, 'page_content'):
                content = doc.page_content
                # Enhanced parsing
                match = re.search(r"(\d+)\s+([A-Z][A-Za-z\s]+?)\s+([A-Z][A-Za-z\s]+?)(?=\s+-?\d|$)", content)
                if match:
                    numbers = re.findall(r"-?\d+\.\d+|-?\d+", content)
                    numbers = [float(num) for num in numbers if abs(float(num)) < 10000]
                    
                    locations_data.append({
                        'state': match.group(2).strip(),
                        'district': match.group(3).strip(),
                        'values': numbers,
                        'source': doc.metadata.get('source', 'Unknown')
                    })
        
        if not locations_data:
            return "No district-specific groundwater data found."
        
        # Create structured response
        response = "GROUNDWATER DATA ANALYSIS:\n\n"
        for loc in locations_data:
            response += f"📍 {loc['district']}, {loc['state']}:\n"
            if loc['values']:
                for i, value in enumerate(loc['values'][:4]):
                    metric_names = ["Water Level", "Extraction", "Recharge", "Quality"]
                    metric_name = metric_names[i] if i < len(metric_names) else f"Metric {i+1}"
                    response += f"   • {metric_name}: {value}\n"
            response += "\n"
        
        response += "💧 Interpretation: Values represent groundwater parameters. "
        response += "Water levels typically in meters below surface. "
        response += "Extraction/recharge in volumetric units. Quality as index values."
        
        return response
        
    except Exception as e:
        return f"Error in structured query: {str(e)}"