from pathlib import Path

import yaml
from jinja2 import Template


def prompt_template_config(yaml_file, prompt_key):
    prompt_path = Path(__file__).resolve().parents[1] / "prompts" / yaml_file
    with prompt_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return Template(config["prompts"][prompt_key])
