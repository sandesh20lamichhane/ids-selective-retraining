"""List every file of the study with its size, SHA-256 and access status. Usage: python audit/71_manifest.py [71_meta.json] > MANIFEST.csv

Files in git are read from the working copy. Files outside the repository are listed with the hashes that the runs of notebooks 49, 70 and, if its
meta file is given, 71 recorded for their inputs. The same file with two different hashes stops the program.
"""
import csv, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-z'], capture_output=True, text=True, check=True).stdout.split('\0')
out = csv.writer(sys.stdout, lineterminator='\n'); out.writerow(['file', 'bytes', 'sha256', 'access'])
for f in sorted(f for f in files if f and f != 'MANIFEST.csv'):
    b = (ROOT / f).read_bytes(); out.writerow([f, len(b), hashlib.sha256(b).hexdigest(), 'public, in the repository'])
outside = {}
for meta in [ROOT / 'results/49/49_meta.json', ROOT / 'results/70/70_meta.json', *map(Path, sys.argv[1:])]:
    for name, h in json.loads(meta.read_text())['input_sha256'].items():
        name = name.replace('/checkpoints/', '/')  # notebook 71 writes the folder, 49 and 70 do not
        if outside.setdefault(name, h) != h: sys.exit(f'{name} has two different hashes, the second in {meta.name}')
for name, h in sorted(outside.items()):
    kind = 'dataset, not redistributed' if name.startswith('clean/') else 'stream indices and labels, private' if name.startswith('streams/') else 'private binary checkpoint' if name.endswith('.pkl') else 'outside the repository'
    out.writerow([name, '', h, kind])
