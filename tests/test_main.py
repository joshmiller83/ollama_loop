import os
import json
import pathlib
import pytest
from click.testing import CliRunner
import requests_mock
from ollama_loop.main import cli, OLLAMA_GENERATE_URL, OLLAMA_TAGS_URL, save_config, APP_NAME
import click

@pytest.fixture
def runner():
    return CliRunner()

@pytest.fixture
def mock_ollama():
    with requests_mock.Mocker() as m:
        yield m

def test_process_replace_mode(runner, mock_ollama, tmp_path, monkeypatch):
    # Patch config path to use tmp_path
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    
    # Save a default model
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    # Setup input directory
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "test.txt"
    input_file.write_text("Original Content")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "Generated Response"})
    
    # Run
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Summarize", "--mode", "replace"])
    
    # Assert
    assert result.exit_code == 0
    output_file = input_dir / "ollama_loop" / "test.txt"
    assert output_file.exists()
    assert output_file.read_text() == "Generated Response"
    
    # Verify API call
    assert mock_ollama.called
    history = mock_ollama.request_history[0]
    payload = json.loads(history.text)
    assert payload["prompt"] == "Summarize\n\nOriginal Content"
    assert payload["model"] == "test-model"

def test_process_append_mode(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "note.md"
    input_file.write_text("# Title")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "## Summary"})
    
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Analyze", "--mode", "append"])
    
    assert result.exit_code == 0
    output_file = input_dir / "ollama_loop" / "note.md"
    assert output_file.read_text() == "# Title\n\n## Summary"

def test_process_prepend_mode(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "code.py"
    input_file.write_text("print('hello')")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "# Explanation"})
    
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Explain", "--mode", "prepend"])
    
    assert result.exit_code == 0
    output_file = input_dir / "ollama_loop" / "code.py"
    assert output_file.read_text() == "# Explanation\n\nprint('hello')"

def test_skip_non_text_files(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    # Create a binary file (simulated with invalid utf-8 byte)
    binary_file = input_dir / "image.png"
    binary_file.write_bytes(b'\x80\x81')
    
    # Create a normal file too
    text_file = input_dir / "text.txt"
    text_file.write_text("Hello")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "Hi"})
    
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Test"])
    
    assert result.exit_code == 0
    assert "Skipped (Not a text file)" in result.output
    
    # Binary file shouldn't be in output
    assert not (input_dir / "ollama_loop" / "image.png").exists()
    # Text file should be
    assert (input_dir / "ollama_loop" / "text.txt").exists()

def test_skip_directories_and_hidden(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "subfolder").mkdir()
    (input_dir / ".hidden").write_text("secret")
    (input_dir / "visible.txt").write_text("content")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "ok"})
    
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Test"])
    
    assert result.exit_code == 0
    assert (input_dir / "ollama_loop" / "visible.txt").exists()
    assert not (input_dir / "ollama_loop" / ".hidden").exists()
    assert not (input_dir / "ollama_loop" / "subfolder").exists()

def test_api_failure_handling(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "test.txt"
    input_file.write_text("content")
    
    mock_ollama.post(OLLAMA_GENERATE_URL, status_code=500)
    
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Test"])
    
    assert result.exit_code == 0
    assert "Failed (API Error)" in result.output
    assert not (input_dir / "ollama_loop" / "test.txt").exists()

def test_interactive_model_selection(runner, mock_ollama, tmp_path, monkeypatch):
    # Mock config path
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    
    # Ensure config does not exist
    if config_file.exists():
        config_file.unlink()

    # Mock fetching tags
    mock_ollama.get(OLLAMA_TAGS_URL, json={"models": [{"name": "llama3:latest"}, {"name": "codellama:latest"}]})
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "ok"})
    
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "test.txt"
    input_file.write_text("content")
    
    # Interactive input: 2 (select codellama), y (save default)
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Test"], input="2\ny\n")
    
    assert result.exit_code == 0
    assert "Fetching available models from Ollama..." in result.output
    assert "1. llama3:latest" in result.output
    assert "2. codellama:latest" in result.output
    assert "Configuration saved." in result.output
    assert "Using model: codellama:latest" in result.output
    
    # Verify it was saved
    with open(config_file, 'r') as f:
        config = json.load(f)
        assert config['default_model'] == "codellama:latest"

def test_cli_overrides_config(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    
    # Save a default
    with open(config_file, 'w') as f:
        json.dump({"default_model": "saved-model"}, f)
        
    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "ok"})
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "test.txt"
    input_file.write_text("content")
    
    # Run with explicit model
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Test", "--model", "cli-model"])
    
    assert result.exit_code == 0
    assert "Using model: cli-model" in result.output
    
    # Verify API used the override
    history = mock_ollama.request_history[0]
    payload = json.loads(history.text)
    assert payload['model'] == "cli-model"

def test_sort_order(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "a.txt").write_text("a")
    (input_dir / "b.txt").write_text("b")
    (input_dir / "c.txt").write_text("c")

    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "ok"})

    # Test Descending
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Test", "--sort", "desc"])
    
    assert result.exit_code == 0
    # Output should show processing c, b, a
    assert "Processing file: c.txt" in result.output
    assert result.output.index("Processing file: c.txt") < result.output.index("Processing file: b.txt")
    assert result.output.index("Processing file: b.txt") < result.output.index("Processing file: a.txt")

def test_context_window(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text("line1\nline2\nline3")
    (input_dir / "2.txt").write_text("target content")
    (input_dir / "3.txt").write_text("next1\nnext2\nnext3")

    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "ok"})

    # Run with context lines=2
    # File order is 1.txt, 2.txt, 3.txt (default asc)
    # When processing 2.txt, it should have last 2 lines of 1.txt and first 2 lines of 3.txt
    
    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Test", "--context", "2"])
    
    assert result.exit_code == 0
    
    # Find the request for 2.txt
    # There should be 3 requests. 2.txt is the second one.
    assert len(mock_ollama.request_history) == 3
    
    # Request for 2.txt
    history_item = mock_ollama.request_history[1]
    payload = json.loads(history_item.text)
    prompt_content = payload['prompt']
    
    assert "<current_file>\n" + "target content" + "\n</current_file>" in prompt_content
    
    # Check previous context (last 2 lines of 1.txt)
    assert "<previous_context>\n" + "line2\nline3" + "\n</previous_context>" in prompt_content
    
    # Check next context (first 2 lines of 3.txt)
    assert "<next_context>\n" + "next1\nnext2" + "\n</next_context>" in prompt_content
    
    # Check instruction text
    assert "You must ONLY process and respond to the content within <current_file>." in prompt_content

def test_context_window_edge_cases(runner, mock_ollama, tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("ollama_loop.main.get_config_path", lambda: str(config_file))
    with open(config_file, 'w') as f:
        json.dump({"default_model": "test-model"}, f)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "a.txt").write_text("content a")
    (input_dir / "b.txt").write_text("content b")

    mock_ollama.post(OLLAMA_GENERATE_URL, json={"response": "ok"})

    result = runner.invoke(cli, ["process", str(input_dir), "--prompt", "Test", "--context", "1"])
    
    # First file (a.txt) should have next context (b.txt) but NO previous context
    req_a = mock_ollama.request_history[0]
    payload_a = json.loads(req_a.text)
    assert "<current_file>\n" + "content a" + "\n</current_file>" in payload_a['prompt']
    assert "<next_context>\n" + "content b" + "\n</next_context>" in payload_a['prompt']
    # Check for the tag block specifically, not just the string
    assert "<previous_context>\n" not in payload_a['prompt']

    # Last file (b.txt) should have previous context (a.txt) but NO next context
    req_b = mock_ollama.request_history[1]
    payload_b = json.loads(req_b.text)
    assert "<current_file>\n" + "content b" + "\n</current_file>" in payload_b['prompt']
    assert "<previous_context>\n" + "content a" + "\n</previous_context>" in payload_b['prompt']
    assert "<next_context>\n" not in payload_b['prompt']

def test_combine_command(runner, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "a.txt").write_text("content a")
    (input_dir / "b.txt").write_text("content b")
    (input_dir / "c.txt").write_text("content c")

    # Run combine, expect descending sort by default (c, b, a)
    result = runner.invoke(cli, ["combine", str(input_dir)])
    
    assert result.exit_code == 0
    output_file = input_dir / "combined.txt"
    assert output_file.exists()
    content = output_file.read_text()
    
    # Verify order
    assert content.index("FILE: c.txt") < content.index("FILE: b.txt")
    assert content.index("FILE: b.txt") < content.index("FILE: a.txt")
    
    # Verify content format
    assert "--- START FILE: c.txt ---\ncontent c\n--- END FILE: c.txt ---" in content