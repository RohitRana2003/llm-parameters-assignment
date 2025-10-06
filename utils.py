"""
Utility functions for LLM Parameters Assignment
"""
import os
import json
import time
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd

def create_output_file(experiment_name: str, content: str) -> str:
    """Create an output markdown file with experiment results."""
    filename = f"outputs/{experiment_name}_examples.md"
    
    # Create header with timestamp
    header = f"""# {experiment_name.replace('_', ' ').title()} Experiment Results

**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

"""
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(header + content)
    
    return filename

def format_experiment_result(prompt: str, parameters: Dict[str, Any], output: str, notes: str = "") -> str:
    """Format a single experiment result for markdown output."""
    param_str = ", ".join([f"{k}={v}" for k, v in parameters.items()])
    
    result = f"""## Experiment: {param_str}

**Prompt:** {prompt}

**Parameters:** 
{json.dumps(parameters, indent=2)}

text

**Output:**
{output}

text

**Notes:** {notes}

---

"""
    return result

def save_experiment_to_csv(experiment_name: str, results: List[Dict]) -> str:
    """Save experiment results to CSV format."""
    df = pd.DataFrame(results)
    filename = f"outputs/{experiment_name}_results.csv"
    df.to_csv(filename, index=False)
    return filename

def calculate_text_diversity_metrics(text: str) -> Dict[str, float]:
    """Calculate basic diversity metrics for generated text."""
    words = text.lower().split()
    
    if not words:
        return {"unique_words_ratio": 0.0, "average_word_length": 0.0}
    
    unique_words = set(words)
    unique_ratio = len(unique_words) / len(words) if words else 0
    avg_word_length = sum(len(word) for word in words) / len(words) if words else 0
    
    return {
        "unique_words_ratio": round(unique_ratio, 3),
        "average_word_length": round(avg_word_length, 2),
        "total_words": len(words),
        "unique_words": len(unique_words)
    }

def create_summary_table(results: List[Dict]) -> str:
    """Create a markdown table summarizing experiment results."""
    if not results:
        return "No results to summarize."
    
    table_header = "| Parameters | Output Snippet | Notes | Diversity Metrics |\n|---|---|---|---|\n"
    
    table_rows = []
    for result in results:
        params = ", ".join([f"{k}={v}" for k, v in result.get('parameters', {}).items()])
        snippet = result.get('output', '')[:100] + "..." if len(result.get('output', '')) > 100 else result.get('output', '')
        notes = result.get('notes', '')
        
        # Calculate diversity metrics
        metrics = calculate_text_diversity_metrics(result.get('output', ''))
        metrics_str = f"Unique: {metrics['unique_words_ratio']}, Words: {metrics['total_words']}"
        
        # Escape pipe characters for markdown
        snippet = snippet.replace('|', '\\|')
        notes = notes.replace('|', '\\|')
        
        row = f"| {params} | {snippet} | {notes} | {metrics_str} |"
        table_rows.append(row)
    
    return table_header + "\n".join(table_rows)

def load_env_variables():
    """Load environment variables from .env file if it exists."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
        print("✅ Environment variables loaded from .env file")
    except ImportError:
        print("⚠️  python-dotenv not installed. Using system environment variables.")
    except Exception:
        pass  # Silently continue if .env doesn't exist

def validate_api_keys() -> Dict[str, bool]:
    """Validate if API keys are available."""
    return {
        "openai": bool(os.getenv("OPENAI_API_KEY")),
        "huggingface": bool(os.getenv("HUGGINGFACE_TOKEN"))
    }

def print_api_status():
    """Print the status of API keys."""
    status = validate_api_keys()
    print("\n🔑 API Key Status:")
    print(f"  OpenAI: {'✅ Available' if status['openai'] else '❌ Missing (set OPENAI_API_KEY)'}")
    print(f"  HuggingFace: {'✅ Available' if status['huggingface'] else '⚠️  Optional (set HUGGINGFACE_TOKEN)'}")
    
    if not any(status.values()):
        print("\n⚠️  No API keys found. Using local HuggingFace models only.")