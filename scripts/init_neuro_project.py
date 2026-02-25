#!/usr/bin/env python
import argparse
from pathlib import Path

TEMPLATE_FILES = {
    "train.py": """import argparse\n\ndef main():\n    parser = argparse.ArgumentParser()\n    parser.add_argument('--config', required=True)\n    args = parser.parse_args()\n    print(f'Run training with config: {args.config}')\n\nif __name__ == '__main__':\n    main()\n""",
    "eval.py": """import argparse\n\ndef main():\n    parser = argparse.ArgumentParser()\n    parser.add_argument('--config', required=True)\n    parser.add_argument('--ckpt', required=True)\n    args = parser.parse_args()\n    print(f'Evaluate ckpt {args.ckpt} with config: {args.config}')\n\nif __name__ == '__main__':\n    main()\n""",
    "configs/base.yaml": """seed: 42\ntask: classification\nmodel:\n  name: baseline\ntrain:\n  epochs: 100\n  batch_size: 64\n  lr: 0.001\n""",
    "datasets/__init__.py": "",
    "models/__init__.py": "",
    "utils/__init__.py": "",
    "plots/.gitkeep": "",
}


def main():
    parser = argparse.ArgumentParser(description='Scaffold neuro DL project tree.')
    parser.add_argument('--root', default='.')
    parser.add_argument('--project', required=True)
    args = parser.parse_args()

    base = Path(args.root).resolve() / args.project
    base.mkdir(parents=True, exist_ok=True)

    for rel_path, content in TEMPLATE_FILES.items():
        path = base / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(content, encoding='utf-8')

    print(f'Created project scaffold at: {base}')


if __name__ == '__main__':
    main()
