"""Execute chapter notebooks from a fresh kernel, save outputs, and stop on any error.

Usage (from the repository root):
    .venv/Scripts/python.exe scripts/verify_notebooks.py            # all chapters
    .venv/Scripts/python.exe scripts/verify_notebooks.py --chapter 2 3
"""
from pathlib import Path
import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
import time

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def check_sources(chapters):
    manifest = json.loads((ROOT / 'data/SOURCES.json').read_text(encoding='utf-8'))
    for item in manifest['files']:
        path = ROOT / item['path']
        needed = not item.get('chapters') or set(item['chapters']) & set(chapters)
        if not needed:
            continue
        if item.get('prepared_by'):
            if not path.exists():
                raise FileNotFoundError(f"{item['path']} missing: run {item['prepared_by']} first")
            if path.is_dir():
                continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item['sha256']:
            raise ValueError(f"Checksum mismatch: {item['path']}")
    print('Data sources verified.', flush=True)


def main():
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chapter', type=int, nargs='+', choices=range(1, 9))
    args = parser.parse_args()
    chapters = args.chapter or list(range(1, 9))
    check_sources(chapters)

    # Avoid launching a thread pool per linear algebra operation on small matrices.
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    cache = ROOT / '.cache'
    cache.mkdir(exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(cache / 'matplotlib')
    os.environ['IPYTHONDIR'] = str(cache / 'ipython')
    os.environ['SCIKIT_LEARN_DATA'] = str(cache / 'scikit_learn_data')
    runtime = ROOT / 'tmp/jupyter'
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ['JUPYTER_RUNTIME_DIR'] = str(runtime)

    report_path = ROOT / 'tmp/last_execution.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    with tempfile.TemporaryDirectory(dir=runtime) as kernel_dir:
        # The kernel runs on exactly this interpreter, never on another environment.
        spec_dir = Path(kernel_dir) / 'kernels/python3'
        spec_dir.mkdir(parents=True)
        (spec_dir / 'kernel.json').write_text(json.dumps({
            'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'Python 3 (.venv)', 'language': 'python',
        }), encoding='utf-8')
        os.environ['JUPYTER_PATH'] = kernel_dir
        for chapter in chapters:
            path = next((ROOT / 'notebooks').glob(f'chapter_{chapter:02d}_*.ipynb'))
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            print(f'Executing Chapter {chapter}: {path.name}', flush=True)
            start = time.time()
            client = NotebookClient(notebook, timeout=3600, kernel_name='python3',
                                    resources={'metadata': {'path': str(ROOT / 'notebooks')}})
            client.execute()
            nbformat.validate(notebook)
            code = [c for c in notebook.cells if c.cell_type == 'code']
            errors = [o for c in code for o in c.outputs if o.output_type == 'error']
            if [c.execution_count for c in code] != list(range(1, len(code) + 1)):
                raise RuntimeError(f'Chapter {chapter} has incomplete execution counts')
            if errors:
                raise RuntimeError(f'Chapter {chapter} contains execution errors')
            nbformat.write(notebook, path)
            stderr = sum(o.output_type == 'stream' and o.name == 'stderr'
                         for c in code for o in c.outputs)
            figures = sum('image/png' in o.get('data', {}) for c in code for o in c.outputs)
            report[str(chapter)] = {'notebook': path.name, 'code_cells': len(code),
                                    'figures': figures, 'stderr_outputs': stderr,
                                    'seconds': round(time.time() - start, 1)}
            print(f'PASS Chapter {chapter}: {len(code)} code cells, {figures} figures, '
                  f'{stderr} stderr outputs, {report[str(chapter)]["seconds"]} s', flush=True)
            report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
