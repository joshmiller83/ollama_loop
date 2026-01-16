import click
import os
import requests
import pathlib
import json

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"

APP_NAME = "ollama_loop"

def get_config_path():
    """Returns the path to the configuration file."""
    app_dir = click.get_app_dir(APP_NAME)
    os.makedirs(app_dir, exist_ok=True)
    return os.path.join(app_dir, "config.json")

def load_config():
    """Loads the configuration from disk."""
    config_path = get_config_path()
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}

def save_config(config):
    """Saves the configuration to disk."""
    config_path = get_config_path()
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)

def get_ollama_models():
    """Fetches the list of available models from Ollama."""
    try:
        response = requests.get(OLLAMA_TAGS_URL)
        response.raise_for_status()
        models_data = response.json().get('models', [])
        return [m['name'] for m in models_data]
    except requests.RequestException:
        return []

def get_file_lines(file_path, num_lines, from_end=False):
    """Reads the specified number of lines from the beginning or end of a file."""
    try:
        content = file_path.read_text(encoding='utf-8')
        lines = content.splitlines()
        if not lines:
            return ""
        
        if from_end:
            selected_lines = lines[-num_lines:]
        else:
            selected_lines = lines[:num_lines]
            
        return "\n".join(selected_lines)
    except (UnicodeDecodeError, OSError):
        return ""

def call_ollama(model, prompt, content):
    """Sends the prompt and content to Ollama and returns the response."""
    full_prompt = f"{prompt}\n\n{content}"
    
    payload = {
        "model": model,
        "prompt": full_prompt,
        "stream": False
    }
    
    try:
        response = requests.post(OLLAMA_GENERATE_URL, json=payload)
        response.raise_for_status()
        return response.json().get('response', '')
    except requests.RequestException as e:
        click.echo(f"Error communicating with Ollama: {e}", err=True)
        return None

def resolve_model(model_arg):
    """
    Determines which model to use.
    Priority:
    1. CLI argument (--model)
    2. Saved configuration
    3. Interactive selection (and save)
    """
    if model_arg:
        return model_arg

    config = load_config()
    saved_model = config.get('default_model')
    
    if saved_model:
        return saved_model

    # Interactive selection
    click.echo("No model specified and no default found.")
    click.echo("Fetching available models from Ollama...")
    
    available_models = get_ollama_models()
    
    if not available_models:
        click.echo("Could not fetch models. Please ensure Ollama is running.")
        # Fallback if we can't fetch list, though this might fail later
        return click.prompt("Please enter the model name manually", default="llama3")

    click.echo("Available models:")
    for idx, name in enumerate(available_models, 1):
        click.echo(f"{idx}. {name}")

    choice_idx = click.prompt("Select a model by number", type=int, default=1)
    
    if 1 <= choice_idx <= len(available_models):
        selected_model = available_models[choice_idx - 1]
        
        if click.confirm(f"Save '{selected_model}' as default?", default=True):
            config['default_model'] = selected_model
            save_config(config)
            click.echo("Configuration saved.")
            
        return selected_model
    else:
        click.echo("Invalid selection. Using default 'llama3'.")
        return "llama3"

@click.group()
def cli():
    """A CLI tool to process files using Ollama."""
    pass

@cli.command()
@click.argument('folder', type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path))
@click.option('--prompt', '-p', required=True, help='The prompt to send to Ollama.')
@click.option('--model', '-m', help='The Ollama model to use. Overrides saved default.')
@click.option(
    '--mode',
    type=click.Choice(['replace', 'append', 'prepend'], case_sensitive=False),
    default='replace',
    help='Output mode: replace file with response, or append/prepend response to original content.'
)
@click.option(
    '--sort',
    type=click.Choice(['asc', 'desc'], case_sensitive=False),
    default='asc',
    help='Sort order for processing files (by filename).'
)
@click.option(
    '--context', '-c',
    type=int,
    default=0,
    help='Number of lines to include from previous and next files as context.'
)
def process(folder, prompt, model, mode, sort, context):
    """Process files in FOLDER using Ollama with PROMPT."""
    
    # Resolve the model to use
    final_model = resolve_model(model)
    if not final_model:
        click.echo("Error: No model selected. Exiting.", err=True)
        return

    output_dir = folder / "ollama_loop"
    output_dir.mkdir(exist_ok=True)

    click.echo(f"Processing folder: {folder}")
    click.echo(f"Output directory: {output_dir}")
    click.echo(f"Using model: {final_model}")
    click.echo(f"Mode: {mode}")
    click.echo(f"Sort: {sort}")
    if context > 0:
        click.echo(f"Context lines: {context}")

    # Gather and sort files
    files = [f for f in folder.iterdir() if not f.is_dir() and not f.name.startswith('.')]
    files.sort(key=lambda f: f.name, reverse=(sort == 'desc'))

    for i, file_path in enumerate(files):
        click.echo(f"Processing file: {file_path.name}...", nl=False) 
        
        try:
            content = file_path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            click.echo(" Skipped (Not a text file)")
            continue

        # Construct Prompt with Context
        if context > 0:
            previous_context = ""
            next_context = ""
            
            if i > 0:
                previous_context = get_file_lines(files[i-1], context, from_end=True)
            
            if i < len(files) - 1:
                next_context = get_file_lines(files[i+1], context, from_end=False)
            
            final_content = "The following content contains the target file to process, wrapped in <current_file>."
            if previous_context or next_context:
                final_content += " It also contains context from neighboring files wrapped in <previous_context> or <next_context> tags. " \
                                 "These are provided ONLY for transition context. "
            final_content += "You must ONLY process and respond to the content within <current_file>.\n\n"
            
            if previous_context:
                final_content += f"<previous_context>\n{previous_context}\n</previous_context>\n\n"
            
            final_content += f"<current_file>\n{content}\n</current_file>"
            
            if next_context:
                final_content += f"\n\n<next_context>\n{next_context}\n</next_context>"
            
            content_to_send = final_content
        else:
            content_to_send = content
            
        response_text = call_ollama(final_model, prompt, content_to_send)
        
        if response_text is None:
            click.echo(" Failed (API Error)")
            continue

        output_content = ""
        if mode == 'replace':
            output_content = response_text
        elif mode == 'append':
            # Use original content (not wrapped) for appending
            output_content = f"{content}\n\n{response_text}"
        elif mode == 'prepend':
             # Use original content (not wrapped) for appending
            output_content = f"{response_text}\n\n{content}"
            
        output_file = output_dir / file_path.name
        output_file.write_text(output_content, encoding='utf-8')
        
        click.echo(" Done")

@cli.command()
@click.argument('folder', type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path))
@click.option(
    '--output', '-o',
    default='combined.txt',
    help='Name of the output file.'
)
@click.option(
    '--sort',
    type=click.Choice(['asc', 'desc'], case_sensitive=False),
    default='desc',
    help='Sort order for combining files (by filename). Defaults to descending.'
)
def combine(folder, output, sort):
    """Combines all text files in FOLDER into a single file."""
    click.echo(f"Combining files in: {folder}")
    click.echo(f"Sort order: {sort}")
    
    # Gather and sort files
    files = [f for f in folder.iterdir() if not f.is_dir() and not f.name.startswith('.')]
    files.sort(key=lambda f: f.name, reverse=(sort == 'desc'))
    
    combined_content = []
    
    for file_path in files:
        if file_path.name == output:
            continue
            
        try:
            text = file_path.read_text(encoding='utf-8')
            combined_content.append(f"--- START FILE: {file_path.name} ---\n{text}\n--- END FILE: {file_path.name} ---\n")
            click.echo(f"Added: {file_path.name}")
        except UnicodeDecodeError:
            click.echo(f"Skipped (Binary): {file_path.name}")
            
    output_path = folder / output
    output_path.write_text("\n".join(combined_content), encoding='utf-8')
    click.echo(f"Successfully combined {len(combined_content)} files into {output_path}")

def main():
    cli()

if __name__ == "__main__":
    main()
