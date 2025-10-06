"""
Experiment Runner for LLM Parameter Testing
"""
from src.llm_client import LLMClient
from utils import format_experiment_result, create_output_file, save_experiment_to_csv
from config import DEFAULT_SETTINGS
from typing import Dict, Any, List
import time


class ExperimentRunner:
    def __init__(self, model_type: str = "auto"):
        self.client = LLMClient(model_type)
        self.results = []
    
    def run_temperature_experiment(self) -> str:
        """Run temperature experiment with different values"""
        print("🌡️  Running Temperature Experiment...")
        
        settings = DEFAULT_SETTINGS["temperature"]
        prompt = settings["prompt"]
        results = []
        
        for temp in settings["values"]:
            print(f"  Testing temperature: {temp}")
            
            params = {"temperature": temp, "max_tokens": 100}
            output = self.client.generate(prompt, **params)
            
            notes = self._analyze_temperature_output(temp, output)
            
            result = {
                "experiment": "temperature",
                "prompt": prompt,
                "parameters": params,
                "output": output,
                "notes": notes
            }
            results.append(result)
        
        # Create markdown output
        content = ""
        for result in results:
            content += format_experiment_result(
                result["prompt"], 
                result["parameters"], 
                result["output"], 
                result["notes"]
            )
        
        filename = create_output_file("temperature", content)
        save_experiment_to_csv("temperature", results)
        
        print(f"✅ Temperature experiment completed. Results saved to {filename}")
        return filename
    
    def run_top_p_top_k_experiment(self) -> str:
        """Run top-p and top-k sampling experiment"""
        print("🎯 Running Top-p/Top-k Experiment...")
        
        settings = DEFAULT_SETTINGS["top_p_top_k"]
        prompt = settings["prompt"]
        results = []
        
        # Test top-p values
        for top_p in settings["top_p_values"]:
            print(f"  Testing top_p: {top_p}")
            
            params = {"top_p": top_p, "temperature": 0.8, "max_tokens": 100}
            output = self.client.generate(prompt, **params)
            
            notes = f"Top-p sampling with p={top_p}. Controls cumulative probability threshold."
            
            result = {
                "experiment": "top_p",
                "prompt": prompt,
                "parameters": params,
                "output": output,
                "notes": notes
            }
            results.append(result)
        
        # Test top-k values (only for HuggingFace)
        if self.client.model_type == "huggingface":
            for top_k in settings["top_k_values"]:
                print(f"  Testing top_k: {top_k}")
                
                params = {"top_k": top_k, "temperature": 0.8, "max_tokens": 100}
                output = self.client.generate(prompt, **params)
                
                notes = f"Top-k sampling with k={top_k}. Limits to top {top_k} most probable tokens."
                
                result = {
                    "experiment": "top_k",
                    "prompt": prompt,
                    "parameters": params,
                    "output": output,
                    "notes": notes
                }
                results.append(result)
        
        # Create output
        content = ""
        for result in results:
            content += format_experiment_result(
                result["prompt"], 
                result["parameters"], 
                result["output"], 
                result["notes"]
            )
        
        filename = create_output_file("top_p_top_k", content)
        save_experiment_to_csv("top_p_top_k", results)
        
        print(f"✅ Top-p/Top-k experiment completed. Results saved to {filename}")
        return filename
    
    def run_penalties_experiment(self) -> str:
        """Run frequency and presence penalty experiment"""
        print("🚫 Running Penalties Experiment...")
        
        settings = DEFAULT_SETTINGS["penalties"]
        prompt = settings["prompt"]
        results = []
        
        if self.client.model_type == "openai":
            # Test frequency penalty
            for freq_penalty in settings["frequency_penalty"]:
                print(f"  Testing frequency_penalty: {freq_penalty}")
                
                params = {"frequency_penalty": freq_penalty, "max_tokens": 150}
                output = self.client.generate(prompt, **params)
                
                notes = f"Frequency penalty {freq_penalty} - reduces repetition of frequently used tokens"
                
                result = {
                    "experiment": "frequency_penalty",
                    "prompt": prompt,
                    "parameters": params,
                    "output": output,
                    "notes": notes
                }
                results.append(result)
            
            # Test presence penalty
            for pres_penalty in settings["presence_penalty"]:
                print(f"  Testing presence_penalty: {pres_penalty}")
                
                params = {"presence_penalty": pres_penalty, "max_tokens": 150}
                output = self.client.generate(prompt, **params)
                
                notes = f"Presence penalty {pres_penalty} - encourages new topics/words"
                
                result = {
                    "experiment": "presence_penalty",
                    "prompt": prompt,
                    "parameters": params,
                    "output": output,
                    "notes": notes
                }
                results.append(result)
        else:
            # For HuggingFace, use no_repeat_ngram_size as alternative
            params = {"temperature": 0.8, "max_tokens": 150}
            output = self.client.generate(prompt, **params)
            
            notes = "HuggingFace model using no_repeat_ngram_size=2 for repetition control"
            
            result = {
                "experiment": "repetition_control",
                "prompt": prompt,
                "parameters": params,
                "output": output,
                "notes": notes
            }
            results.append(result)
        
        # Create output
        content = ""
        for result in results:
            content += format_experiment_result(
                result["prompt"], 
                result["parameters"], 
                result["output"], 
                result["notes"]
            )
        
        filename = create_output_file("penalties", content)
        save_experiment_to_csv("penalties", results)
        
        print(f"✅ Penalties experiment completed. Results saved to {filename}")
        return filename
    
    def run_stop_max_tokens_experiment(self) -> str:
        """Run stop sequences and max tokens experiment"""
        print("🛑 Running Stop/Max Tokens Experiment...")
        
        settings = DEFAULT_SETTINGS["stop_max_tokens"]
        prompt = settings["prompt"]
        results = []
        
        # Test different max_tokens values
        for max_tokens in settings["max_tokens"]:
            print(f"  Testing max_tokens: {max_tokens}")
            
            params = {"max_tokens": max_tokens, "temperature": 0.8}
            output = self.client.generate(prompt, **params)
            
            notes = f"Max tokens limit: {max_tokens}. Controls output length."
            
            result = {
                "experiment": "max_tokens",
                "prompt": prompt,
                "parameters": params,
                "output": output,
                "notes": notes
            }
            results.append(result)
        
        # Test stop sequences (OpenAI only)
        if self.client.model_type == "openai":
            for stop_seq in settings["stop_sequences"]:
                print(f"  Testing stop sequences: {stop_seq}")
                
                params = {"stop": stop_seq, "max_tokens": 200, "temperature": 0.8}
                output = self.client.generate(prompt, **params)
                
                notes = f"Stop sequences: {stop_seq}. Should stop generation at specified tokens."
                
                result = {
                    "experiment": "stop_sequences",
                    "prompt": prompt,
                    "parameters": params,
                    "output": output,
                    "notes": notes
                }
                results.append(result)
        
        # Create output
        content = ""
        for result in results:
            content += format_experiment_result(
                result["prompt"], 
                result["parameters"], 
                result["output"], 
                result["notes"]
            )
        
        filename = create_output_file("stop_max_tokens", content)
        save_experiment_to_csv("stop_max_tokens", results)
        
        print(f"✅ Stop/Max tokens experiment completed. Results saved to {filename}")
        return filename

    def run_beam_search_experiment(self) -> str:
        """Run beam search experiment (HuggingFace only)"""
        print("🔍 Running Beam Search Experiment...")
        
        settings = DEFAULT_SETTINGS["beam_search"]
        prompt = settings["prompt"]
        results = []
        
        if self.client.model_type == "huggingface":
            # Test different beam sizes
            for num_beams in settings["num_beams"]:
                for length_penalty in settings["length_penalty"]:
                    print(f"  Testing beams: {num_beams}, length_penalty: {length_penalty}")
                    
                    params = {
                        "num_beams": num_beams,
                        "length_penalty": length_penalty,
                        "max_tokens": 100,
                        "temperature": 0.8 if num_beams == 1 else 1.0
                    }
                    output = self.client.generate(prompt, **params)
                    
                    notes = f"Beam search with {num_beams} beams, length penalty {length_penalty}"
                    
                    result = {
                        "experiment": "beam_search",
                        "prompt": prompt,
                        "parameters": params,
                        "output": output,
                        "notes": notes
                    }
                    results.append(result)
        else:
            # For OpenAI, just note that beam search isn't directly available
            params = {"temperature": 0.2, "max_tokens": 100}
            output = self.client.generate(prompt, **params)
            
            notes = "OpenAI doesn't support beam search directly. Using low temperature for more focused output."
            
            result = {
                "experiment": "beam_search_alternative",
                "prompt": prompt,
                "parameters": params,
                "output": output,
                "notes": notes
            }
            results.append(result)
        
        # Create output
        content = ""
        for result in results:
            content += format_experiment_result(
                result["prompt"], 
                result["parameters"], 
                result["output"], 
                result["notes"]
            )
        
        filename = create_output_file("beam_search", content)
        save_experiment_to_csv("beam_search", results)
        
        print(f"✅ Beam search experiment completed. Results saved to {filename}")
        return filename

    def run_open_assignment_experiment(self) -> str:
        """Run custom/open assignment experiment exploring advanced parameters"""
        print("🎨 Running Open Assignment Experiment...")
        
        prompt = "The future of artificial intelligence is"
        results = []
        
        if self.client.model_type == "openai":
            # Test different parameter combinations for various use cases
            combinations = [
                {
                    "params": {"temperature": 0.2, "top_p": 0.3, "max_tokens": 100},
                    "description": "Conservative/Factual - Low creativity, focused responses",
                    "use_case": "Factual Q&A, Documentation"
                },
                {
                    "params": {"temperature": 1.0, "top_p": 0.9, "frequency_penalty": 0.3, "presence_penalty": 0.3, "max_tokens": 100},
                    "description": "Creative Writing - Balanced creativity with novelty",
                    "use_case": "Creative Writing, Content Generation"
                },
                {
                    "params": {"temperature": 0.0, "top_p": 0.1, "max_tokens": 100},
                    "description": "Structured Output - Deterministic for consistency",
                    "use_case": "JSON Output, Code Generation"
                }
            ]
            
            for combo in combinations:
                print(f"  Testing: {combo['description']}")
                
                output = self.client.generate(prompt, **combo["params"])
                
                result = {
                    "experiment": "parameter_combination",
                    "prompt": prompt,
                    "parameters": combo["params"],
                    "output": output,
                    "notes": f"{combo['description']} - Use case: {combo['use_case']}"
                }
                results.append(result)
        
        # Test repetition penalties for HuggingFace
        if self.client.model_type == "huggingface":
            repetition_penalties = [1.0, 1.2, 1.5]
            
            for rep_penalty in repetition_penalties:
                print(f"  Testing repetition penalty: {rep_penalty}")
                
                params = {
                    "temperature": 0.8,
                    "max_tokens": 100,
                    "repetition_penalty": rep_penalty
                }
                output = self.client.generate(prompt, **params)
                
                notes = f"Repetition penalty {rep_penalty} - Higher values discourage repetition"
                
                result = {
                    "experiment": "repetition_penalty",
                    "prompt": prompt,
                    "parameters": params,
                    "output": output,
                    "notes": notes
                }
                results.append(result)
        
        # Test consistency with temperature=0
        print("  Testing output consistency...")
        consistency_params = {"temperature": 0.0, "max_tokens": 50}
        
        for i in range(3):
            output = self.client.generate(prompt, **consistency_params)
            
            result = {
                "experiment": "consistency_test",
                "prompt": prompt,
                "parameters": consistency_params,
                "output": output,
                "notes": f"Consistency test run {i+1} - Should be identical with temperature=0"
            }
            results.append(result)
        
        # Create output
        content = ""
        for result in results:
            content += format_experiment_result(
                result["prompt"], 
                result["parameters"], 
                result["output"], 
                result["notes"]
            )
        
        filename = create_output_file("open_assignment", content)
        save_experiment_to_csv("open_assignment", results)
        
        print(f"✅ Open assignment experiment completed. Results saved to {filename}")
        return filename

    def run_all_experiments(self) -> List[str]:
        """Run all experiments in sequence"""
        print("🚀 Running ALL Experiments...")
        print(f"Using model type: {self.client.model_type}")
        print("-" * 50)
        
        filenames = []
        experiments = [
            ("Temperature", self.run_temperature_experiment),
            ("Top-p/Top-k", self.run_top_p_top_k_experiment),
            ("Penalties", self.run_penalties_experiment),
            ("Stop/Max Tokens", self.run_stop_max_tokens_experiment),
            ("Beam Search", self.run_beam_search_experiment),
            ("Open Assignment", self.run_open_assignment_experiment)
        ]
        
        for name, experiment_func in experiments:
            try:
                print(f"\n🔬 Starting {name} experiment...")
                filename = experiment_func()
                filenames.append(filename)
                time.sleep(1)  # Brief pause between experiments
            except Exception as e:
                print(f"❌ Error in {name} experiment: {str(e)}")
                continue
        
        print(f"\n" + "="*50)
        print(f"✅ ALL EXPERIMENTS COMPLETED!")
        print(f"📁 Generated {len(filenames)} result files in 'outputs/' directory")
        print(f"📊 CSV files available for data analysis")
        print("="*50)
        
        return filenames

    def _analyze_temperature_output(self, temperature: float, output: str) -> str:
        """Analyze temperature effects on output"""
        if temperature == 0.0:
            return "Deterministic output - should be consistent across runs"
        elif temperature <= 0.5:
            return "Low creativity - focused and predictable"
        elif temperature <= 1.0:
            return "Balanced creativity and coherence"
        else:
            return "High creativity - more random and diverse"

    def get_experiment_summary(self) -> str:
        """Get a summary of all completed experiments"""
        summary = f"""
# Experiment Summary Report

**Model Type:** {self.client.model_type}
**Total Results:** {len(self.results)}

## Available Output Files:
- outputs/temperature_examples.md
- outputs/top_p_top_k_examples.md  
- outputs/penalties_examples.md
- outputs/stop_max_tokens_examples.md
- outputs/beam_search_examples.md
- outputs/open_assignment_examples.md

## CSV Data Files:
- outputs/temperature_results.csv
- outputs/top_p_top_k_results.csv
- outputs/penalties_results.csv
- outputs/stop_max_tokens_results.csv
- outputs/beam_search_results.csv
- outputs/open_assignment_results.csv

Use these files for detailed analysis and comparison of parameter effects.
"""
        return summary
