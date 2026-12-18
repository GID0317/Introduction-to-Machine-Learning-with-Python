"""Download the datasets that are too large to keep in the repository.

Run once with internet access from the repository root:
    .venv/Scripts/python.exe scripts/prepare_data.py

- IMDb Large Movie Review Dataset v1.0 (Chapter 7), Maas et al. (2011):
  downloaded to .cache/downloads, SHA-256 checked, extracted to .cache/text/aclImdb.
- Labeled Faces in the Wild (Chapter 3) through sklearn.datasets.fetch_lfw_people,
  cached in .cache/scikit_learn_data.
"""
from pathlib import Path
import hashlib
import json
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest = json.loads((ROOT / 'data/SOURCES.json').read_text(encoding='utf-8'))
    imdb = next(item for item in manifest['files'] if item['name'] == 'aclImdb_v1.tar.gz')
    archive = ROOT / imdb['path']
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print('Downloading', imdb['url'])
        urllib.request.urlretrieve(imdb['url'], archive)
    if sha256(archive) != imdb['sha256']:
        raise ValueError('aclImdb_v1.tar.gz checksum mismatch')
    target = CACHE / 'text'
    if not (target / 'aclImdb/train/pos').exists():
        print('Extracting', archive.name)
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter='data')
    print('IMDb ready:', target / 'aclImdb')

    from sklearn.datasets import fetch_lfw_people
    people = fetch_lfw_people(min_faces_per_person=20, resize=0.7,
                              data_home=CACHE / 'scikit_learn_data')
    print('LFW ready:', people.images.shape)


if __name__ == '__main__':
    main()
