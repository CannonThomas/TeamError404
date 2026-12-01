"""Rescore saved answer transcripts without running the model again."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from compare_results import load_run
from runner import score, summarize, write_json


def rescore(source, destination):
    if destination.exists():
        raise ValueError('Use a new destination to preserve earlier scoring.')
    manifest, rows = load_run(source)
    destination.mkdir(parents=True)
    shutil.copy2(source / 'run.json', destination / 'run.json')
    runtime = source / 'runtime.json'
    if runtime.exists():
        shutil.copy2(runtime, destination / runtime.name)
    updated = []
    for row in rows:
        completions = [text for pair in row['debate_responses'] for text in pair]
        if len(completions) != row['unique_model_completions']:
            raise ValueError('This rescorer requires all completions in the saved transcript.')
        new = score(row['expected'], row['baseline_response'], row['debate_responses'],
                    completions, row['generation_batches'], row['elapsed_seconds'])
        updated.append(dict(row, **new))
    size = manifest['question_batch_size']
    for offset in range(0, len(updated), size):
        write_json(destination / f'batch-{offset:04d}.json', updated[offset:offset + size])
    write_json(destination / 'summary.json', summarize(updated))
    write_json(destination / 'scoring.json', {
        'method': 'Explicit FINAL, FINAL ANSWER, or END marker; one numeric answer',
        'source_run': source.name,
        'runner_sha256': hashlib.sha256(Path(__file__).with_name('runner.py').read_bytes()).hexdigest(),
        'new_model_completions': 0,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    rescore(args.source, args.destination)
