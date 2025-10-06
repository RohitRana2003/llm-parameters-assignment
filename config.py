"""
Configuration settings for LLM Parameters Assignment
"""
import os
from typing import Dict, Any

# API Keys and Model Settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

# Model configurations
MODELS = {
    "openai": {
        "gpt-3.5-turbo": {
            "max_tokens": 4096,
            "supports_frequency_penalty": True,
            "supports_presence_penalty": True,
        },
        "gpt-4": {
            "max_tokens": 8192,
            "supports_frequency_penalty": True,
            "supports_presence_penalty": True,
        }
    },
    "huggingface": {
        "gpt2": {
            "max_tokens": 1024,
            "supports_beam_search": True,
        },
        "microsoft/DialoGPT-medium": {
            "max_tokens": 1024,
            "supports_beam_search": True,
        },
        "mistralai/Mistral-7B-Instruct-v0.1": {
            "max_tokens": 4096,
            "supports_beam_search": True,
        }
    }
}

# Default experiment settings
DEFAULT_SETTINGS = {
    "temperature": {
        "values": [0.0, 0.5, 1.0, 1.5],
        "prompt": "Tell me a fun fact about Paris."
    },
    "top_p_top_k": {
        "top_p_values": [0.5, 1.0],
        "top_k_values": [1, 50],
        "prompt": "List 5 synonyms for happy."
    },
    "penalties": {
        "frequency_penalty": [0.8],
        "presence_penalty": [0.8],
        "prompt": "Write 4 lines starting with the word AI."
    },
    "stop_max_tokens": {
        "stop_sequences": [["User:"]],
        "max_tokens": [50, 200],
        "prompt": "Generate a dialogue between User and Assistant."
    },
    "beam_search": {
        "num_beams": [1, 5],
        "length_penalty": [0.8, 1.2],
        "prompt": "Summarize: Artificial Intelligence will change industries like healthcare, finance, and education."
    }
}

# Output directories
OUTPUT_DIR = "outputs"
NOTEBOOKS_DIR = "notebooks"

# Ensure directories exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)
os.makedirs("src", exist_ok=True)
