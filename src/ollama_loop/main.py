import click

@click.command()
@click.argument('folder', type=click.Path(exists=True, file_okay=False))
@click.option('--prompt', '-p', required=True, help='The prompt to send to Ollama.')
@click.option('--model', '-m', default='llama3', help='The Ollama model to use.')
def main(folder, prompt, model):
    """Process files in FOLDER using Ollama with PROMPT."""
    click.echo(f"Processing folder: {folder}")
    click.echo(f"Using model: {model}")
    click.echo(f"Prompt: {prompt}")
    # TODO: Implement file processing and Ollama integration

if __name__ == "__main__":
    main()
