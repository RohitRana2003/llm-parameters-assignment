#!/usr/bin/env python3
"""
CLI tool for running LLM parameter experiments
Usage: python generate.py --experiment temperature --model openai
"""
import click
import os
import sys
from src.experiment_runner import ExperimentRunner
from utils import load_env_variables, print_api_status

@click.command()
@click.option('--experiment',
              type=click.Choice(['temperature', 'top_p_top_k', 'penalties', 'stop_max_tokens', 'beam_search', 'all']),
              default='all',
              help='Which experiment to run')
@click.option('--model',
              type=click.Choice(['openai', 'huggingface', 'auto']),
              default='auto',
              help='Which model type to use')
@click.option('--prompt',
              default=None,
              help='Custom prompt to use (overrides default)')
@click.option('--temperature',
              type=float,
              help='Temperature value for generation')
@click.option('--max_tokens',
              type=int,
              help='Maximum tokens to generate')  # Removed default=150
@click.option('--top_p',
              type=float,
              help='Top-p sampling value')
@click.option('--top_k',
              type=int,
              help='Top-k sampling value')
@click.option('--frequency_penalty',
              type=float,
              help='Frequency penalty (OpenAI only)')
@click.option('--presence_penalty',
              type=float,
              help='Presence penalty (OpenAI only)')
def main(experiment, model, prompt, **kwargs):
    """
    LLM Parameters Assignment CLI Tool
    
    Examples:
        python generate.py --experiment temperature --model openai
        python generate.py --prompt "Tell me about AI" --temperature 0.8 --max_tokens 100
    """
    
    print("🚀 LLM Parameters Assignment")
    print("=" * 50)
    
    # Load environment variables
    load_env_variables()
    print_api_status()
    
    # Check if this is custom generation (user provided specific parameters)
    custom_params_provided = any(v is not None for v in [
        kwargs.get('temperature'), 
        kwargs.get('max_tokens'),
        kwargs.get('top_p'), 
        kwargs.get('top_k'),
        kwargs.get('frequency_penalty'),
        kwargs.get('presence_penalty')
    ])
    
    # If custom parameters AND custom prompt provided, run custom generation
    if custom_params_provided and prompt:
        run_custom_generation(prompt, model, kwargs)
        return
    
    # Otherwise, run experiments
    try:
        runner = ExperimentRunner(model_type=model)
        
        print(f"\n🔬 Running {experiment} experiment(s) with {runner.client.model_type} model...")
        
        if experiment == 'all':
            runner.run_all_experiments()  # Use the run_all_experiments method
        elif experiment == 'temperature':
            runner.run_temperature_experiment()
        elif experiment == 'top_p_top_k':
            runner.run_top_p_top_k_experiment()
        elif experiment == 'penalties':
            runner.run_penalties_experiment()
        elif experiment == 'stop_max_tokens':
            runner.run_stop_max_tokens_experiment()
        elif experiment == 'beam_search':
            runner.run_beam_search_experiment()
        
        print(f"\n📁 Check the 'outputs/' directory for results")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def run_custom_generation(prompt: str, model_type: str, params: dict):
    """Run custom generation with provided parameters"""
    print(f"\n🎯 Custom Generation")
    print(f"Prompt: {prompt}")
    
    # Filter out None values and set defaults
    clean_params = {k: v for k, v in params.items() if v is not None}
    if 'max_tokens' not in clean_params:
        clean_params['max_tokens'] = 150
    
    print(f"Parameters: {clean_params}")
    
    try:
        from src.llm_client import LLMClient
        client = LLMClient(model_type)
        
        output = client.generate(prompt, **clean_params)
        
        print(f"\n📝 Generated Output:")
        print("-" * 30)
        print(output)
        print("-" * 30)
        
    except Exception as e:
        print(f"❌ Generation failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
