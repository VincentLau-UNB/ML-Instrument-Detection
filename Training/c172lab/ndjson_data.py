"""Validate flat-folder NDJSON and write ONLY a reproducibly sampled NDJSON.

This module does not generate YOLO TXT, copy/link images, or create
image caches. Ultralytics' custom YOLODataset reads sampled.ndjson directly.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image

from .data import stable_sample
from .utils import read_json, utc_now, write_json

SPLITS = ('train', 'val', 'test')


def _read_source(cfg: dict):
    source = Path(cfg['dataset']['source_ndjson'])
    images_dir = Path(cfg['dataset']['images_dir'])
    if not source.is_file():
        raise FileNotFoundError(source)
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)
    groups = {s: [] for s in SPLITS}
    seen = set()
    meta = None
    names = None
    digest = hashlib.sha256()
    with source.open('rb') as fh:
        for line_no, binary in enumerate(fh, 1):
            digest.update(binary)
            try:
                record = json.loads(binary.decode('utf-8-sig'))
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f'Invalid NDJSON at line {line_no}') from exc
            if not isinstance(record, dict):
                raise ValueError(f'Expected object on line {line_no}')
            if line_no == 1:
                if record.get('type') != 'dataset' or record.get('task') != 'detect':
                    raise ValueError('First NDJSON record must be a detect dataset header')
                raw = record.get('class_names')
                if not isinstance(raw, dict) or set(raw) != {str(n) for n in range(6)}:
                    raise ValueError('class_names must contain exactly six IDs: 0..5')
                names = [raw[str(n)] for n in range(6)]
                if any(not isinstance(x, str) or not x.strip() for x in names) or len(set(names)) != 6:
                    raise ValueError('Class names must be six distinct nonempty strings')
                meta = record
                continue
            if record.get('type') != 'image' or record.get('split') not in SPLITS:
                raise ValueError(f'Invalid image type/split at line {line_no}')
            original_name = record.get('file')
            if not isinstance(original_name, str):
                raise ValueError(f'Invalid file at line {line_no}')
            # Source NDJSON accepts a basename, a relative path from its own
            # directory, or an absolute path. Every file must still live in
            # the ONE configured images_dir (never outside this dataset).
            original = Path(original_name.replace('\\', '/'))
            name = original.name
            if name in ('', '.', '..') or not name.lower().endswith('.png'):
                raise ValueError(f'Image file must be a PNG at line {line_no}')
            if original.is_absolute():
                candidate = original.resolve()
            elif original.parent == Path('.'):
                candidate = (images_dir / name).resolve()
            else:
                candidate = (source.parent / original).resolve()
            if candidate.parent != images_dir.resolve():
                raise ValueError(f'Image file outside configured images_dir at line {line_no}: {original_name}')
            key = name.casefold()
            if key in seen:
                raise ValueError(f'Duplicate filename across splits: {name}')
            seen.add(key)
            image = candidate
            if not image.is_file():
                raise FileNotFoundError(f'NDJSON line {line_no}: {image}')
            if record.get('width') != cfg['dataset']['width'] or record.get('height') != cfg['dataset']['height']:
                raise ValueError(f'Incorrect image dimensions in NDJSON line {line_no}')
            annotations = record.get('annotations')
            if not isinstance(annotations, dict) or not isinstance(annotations.get('boxes'), list):
                raise ValueError(f'Expected annotations.boxes at line {line_no}')
            for box in annotations['boxes']:
                if not isinstance(box, list) or len(box) != 5:
                    raise ValueError(f'Expected [class,cx,cy,w,h] at line {line_no}')
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
                    raise ValueError(f'Non-numeric box at line {line_no}')
                cl, cx, cy, w, h = box
                if not float(cl).is_integer() or not 0 <= cl < 6 or w <= 0 or h <= 0:
                    raise ValueError(f'Invalid class or box size at line {line_no}')
                eps = 1e-5
                if cx-w/2 < -eps or cx+w/2 > 1+eps or cy-h/2 < -eps or cy+h/2 > 1+eps:
                    raise ValueError(f'Box outside image at line {line_no}')
            record = dict(record)
            record['file'] = name
            # Ignore URLs; the direct Dataset reads only the original images folder.
            record.pop('url', None)
            groups[record['split']].append(record)
    if meta is None:
        raise ValueError('NDJSON is empty')
    if any(not groups[s] for s in SPLITS):
        raise ValueError('Train, val and test must all be nonempty in the original NDJSON')
    if cfg['dataset'].get('strict_image_inventory', True):
        inventory = {p.name.casefold() for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() == '.png'}
        if inventory != seen:
            raise ValueError(f'PNG inventory mismatch: {len(inventory-seen)} unlisted; {len(seen-inventory)} missing')
    for split in SPLITS:
        groups[split].sort(key=lambda record: record['file'].casefold())
    return meta, names, groups, digest.hexdigest()


def _sha_record(record: dict) -> str:
    return hashlib.sha256(json.dumps(record.get('annotations', {}), sort_keys=True).encode('utf-8')).hexdigest()


def prepare_ndjson_dataset(cfg: dict, run_dir: Path, reuse_manifest: Path | None = None) -> dict:
    meta, names, groups, source_hash = _read_source(cfg)
    s = cfg['sampling']
    images_dir = Path(cfg['dataset']['images_dir'])
    if reuse_manifest:
        old = read_json(reuse_manifest)
        if old.get('format_version') != 2 or old.get('source_ndjson_sha256') != source_hash or old['names'] != names:
            raise ValueError('Cannot reuse manifest: incompatible NDJSON dataset, label mapping or format')
        selected = {}
        for split in SPLITS:
            by_name = {r['file']: r for r in groups[split]}
            originals = old['splits'][split]['files']
            keys = [Path(e['image']).name for e in originals]
            if len(keys) != len(set(keys)) or any(k not in by_name for k in keys):
                raise ValueError(f'Reused manifest has duplicate/out-of-split images: {split}')
            selected[split] = [by_name[k] for k in keys]
            for entry, record in zip(originals, selected[split]):
                current = (images_dir / record['file']).stat()
                if (_sha_record(record) != entry.get('annotation_sha256') or
                    current.st_size != entry.get('image_bytes') or
                    current.st_mtime_ns != entry.get('image_mtime_ns')):
                    raise ValueError(f'Image/annotation changed since manifest: {record["file"]}')
    else:
        selected = {split: stable_sample(groups[split], float(s[f'{split}_fraction']), int(s['sampling_seed']), split)
                    for split in SPLITS}

    dest = run_dir / 'dataset'
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    first = dict(meta)
    # The custom YOLODataset reads image paths from images_dir, not from this header.
    first.pop('path', None)
    rows.append(first)
    summary = {'format_version': 2, 'created_at': utc_now(), 'source_kind': 'ndjson',
               'source_ndjson': str(Path(cfg['dataset']['source_ndjson'])),
               'source_ndjson_sha256': source_hash, 'images_dir': str(images_dir),
               'names': names, 'sampling_seed': int(s['sampling_seed']),
               'reused_from': str(reuse_manifest.resolve()) if reuse_manifest else None,
               'sampled_ndjson_file': str((dest / 'sampled.ndjson').resolve()), 'splits': {}}
    for split in SPLITS:
        entries = []
        counts = Counter()
        for record in selected[split]:
            name = record['file']
            image = (images_dir / name).resolve()
            stat = image.stat()
            rows.append(dict(record))
            counts.update(int(box[0]) for box in record['annotations']['boxes'])
            entries.append({'image': str(image), 'annotation_sha256': _sha_record(record),
                            'image_bytes': stat.st_size, 'image_mtime_ns': stat.st_mtime_ns})
        sample = selected[split]
        for record in sample[:int(cfg['dataset']['verify_images'])]:
            image_path = images_dir / record['file']
            with Image.open(image_path) as pic:
                expected_size = (cfg['dataset']['width'], cfg['dataset']['height'])
                if pic.format != 'PNG' or pic.size != expected_size or pic.mode not in ('RGB', 'RGBA'):
                    raise ValueError(
                        f'Expected RGB/RGBA PNG {expected_size[0]}x{expected_size[1]}: '
                        f'{record["file"]!r} (path={image_path}, format={pic.format}, '
                        f'mode={pic.mode}, size={pic.size})'
                    )
        summary['splits'][split] = {'original_count': len(groups[split]), 'sampled_count': len(sample),
                                    'fraction_realized': len(sample)/len(groups[split]),
                                    'class_instances': {names[i]: counts[i] for i in range(6)},
                                    'files': entries}
    (dest / 'sampled.ndjson').write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n' for row in rows), encoding='utf-8')
    # Metadata-only YAML is required to initialize Ultralytics' trainer, but
    # its train/val/test image paths are never scanned by our custom Dataset.
    # All three point to the same original folder; split selection comes ONLY
    # from each NDJSON image record.
    import yaml
    loader_yaml = dest / 'loader.yaml'
    loader_yaml.write_text(yaml.safe_dump({
        'path': str(images_dir.resolve()),
        'train': '.', 'val': '.', 'test': '.',
        'names': {i: name for i, name in enumerate(names)},
        'nc': len(names),
        'c172_ndjson': str((dest / 'sampled.ndjson').resolve()),
    }, sort_keys=False, allow_unicode=True), encoding='utf-8')
    summary['ultralytics_metadata_yaml'] = str(loader_yaml.resolve())
    write_json(dest / 'manifest.json', summary)
    return summary


def sampled_boxes(path: Path) -> dict[str, list[list[float]]]:
    """Get original normalized boxes for optional post-training diagnostics."""
    mapping = {}
    with path.open('r', encoding='utf-8') as fh:
        next(fh)
        for row in fh:
            record = json.loads(row)
            mapping[record['file']] = record['annotations']['boxes']
    return mapping
