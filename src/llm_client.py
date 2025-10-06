"""
LLM Client for both OpenAI and HuggingFace models
"""
import os
import openai
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from typing import Dict, Any, Optional, List
import warnings

class LLMClient:
    def __init__(self, model_type: str = "auto"):
        self.model_type = model_type
        self.openai_client = None
        self.hf_model = None
        self.hf_tokenizer = None
        self.hf_pipeline = None
        
        # Initialize based on available API keys
        if model_type == "auto":
            self._auto_detect_model()
        elif model_type == "openai":
            self._init_openai()
        elif model_type == "huggingface":
            self._init_huggingface()
    
    def _auto_detect_model(self):
        """Auto-detect which model to use based on available API keys"""
        if os.getenv("OPENAI_API_KEY"):
            self._init_openai()
            self.model_type = "openai"
        else:
            self._init_huggingface()
            self.model_type = "huggingface"
    
    def _init_openai(self):
        """Initialize OpenAI client"""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.openai_client = openai.OpenAI(api_key=api_key)
        self.model_name = "gpt-3.5-turbo"
    
    def _init_huggingface(self):
        """Initialize HuggingFace model"""
        self.model_name = "gpt2"
        print(f"Loading HuggingFace model: {self.model_name}")
        
        try:
            self.hf_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.hf_model = AutoModelForCausalLM.from_pretrained(self.model_name)
            
            # Set pad_token if not exists
            if self.hf_tokenizer.pad_token is None:
                self.hf_tokenizer.pad_token = self.hf_tokenizer.eos_token
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using the configured model"""
        if self.model_type == "openai":
            return self._generate_openai(prompt, **kwargs)
        elif self.model_type == "huggingface":
            return self._generate_huggingface(prompt, **kwargs)
    
    def _generate_openai(self, prompt: str, **kwargs) -> str:
        """Generate using OpenAI API"""
        # Map parameters
        params = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": kwargs.get("max_tokens", 150),
            "temperature": kwargs.get("temperature", 1.0),
            "top_p": kwargs.get("top_p", 1.0),
            "frequency_penalty": kwargs.get("frequency_penalty", 0.0),
            "presence_penalty": kwargs.get("presence_penalty", 0.0),
            "stop": kwargs.get("stop", None)
        }
        
        try:
            response = self.openai_client.chat.completions.create(**params)
            return response.choices[0].message.content
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _generate_huggingface(self, prompt: str, **kwargs) -> str:
        """Generate using HuggingFace model"""
        try:
            inputs = self.hf_tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
            
            # Map parameters for HuggingFace
            gen_params = {
                "max_new_tokens": kwargs.get("max_tokens", 150),
                "temperature": kwargs.get("temperature", 1.0),
                "top_p": kwargs.get("top_p", 1.0),
                "top_k": kwargs.get("top_k", 50),
                "do_sample": kwargs.get("temperature", 1.0) > 0,
                "pad_token_id": self.hf_tokenizer.eos_token_id,
                "eos_token_id": self.hf_tokenizer.eos_token_id,
                "num_beams": kwargs.get("num_beams", 1),
                "length_penalty": kwargs.get("length_penalty", 1.0),
                "no_repeat_ngram_size": 2 if kwargs.get("frequency_penalty", 0) > 0 else 0
            }
            
            # Handle stop sequences (limited support)
            if kwargs.get("stop"):
                gen_params["max_new_tokens"] = min(gen_params["max_new_tokens"], 50)
            
            with torch.no_grad():
                outputs = self.hf_model.generate(**inputs, **gen_params)
            
            # Decode only the new tokens
            new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
            generated_text = self.hf_tokenizer.decode(new_tokens, skip_special_tokens=True)
            
            return generated_text.strip()
        except Exception as e:
            return f"Error: {str(e)}"
