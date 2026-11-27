"""CPU-only tests for direct flat-folder NDJSON sampling and loader."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from PIL import Image

from c172lab.config import load_config, validate_config
from c172lab.data import prepare_dataset
from c172lab.direct_loader import load_split_labels
from c172lab.ndjson_data import sampled_boxes
from c172lab.reporting import generate_report


@pytest.fixture()
def sample(tmp_path):
    images = tmp_path / 'source' / 'images'
    images.mkdir(parents=True)
    names = ['airspeed', 'attitude', 'altimeter', 'turn_coordinator', 'heading', 'vertical_speed']
    rows = [{'type': 'dataset', 'task': 'detect', 'name': 'Test',
             'class_names': {str(i): name for i, name in enumerate(names)}}]
    for split in ('train', 'val', 'test'):
        for i in range(6):
            name = f'{split}_{i}.png'
            Image.new('RGB', (1280, 720), (i*12, 0, 40)).save(images / name)
            rows.append({'type': 'image', 'file': name, 'width': 1280, 'height': 720,
                         'split': split, 'annotations': {'boxes': [[i, .5, .5, .1, .1]]}})
    source = images.parent / 'dataset.ndjson'
    source.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    default = Path(__file__).parents[1] / 'configs' / 'default.yaml'
    cfg = yaml.safe_load(default.read_text(encoding='utf-8'))
    cfg['dataset']['source_ndjson'] = str(source)
    cfg['dataset']['images_dir'] = str(images)
    cfg['output']['root'] = str(tmp_path / 'runs')
    cfg['sampling'].update({'train_fraction': .5, 'val_fraction': .5, 'test_fraction': .5})
    cfg_file = tmp_path / 'config.yaml'
    cfg_file.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    return load_config(cfg_file), rows, tmp_path


def _write(cfg, rows):
    Path(cfg['dataset']['source_ndjson']).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def test_prepare_produces_only_ndjson_and_manifest(sample):
    cfg, _, tmp = sample
    run = tmp / 'a'
    summary = prepare_dataset(cfg, run)
    assert set(p.name for p in (run / 'dataset').iterdir()) == {'sampled.ndjson', 'manifest.json', 'loader.yaml'}
    assert sum(x['sampled_count'] for x in summary['splits'].values()) == 9
    rows = [json.loads(s) for s in (run / 'dataset' / 'sampled.ndjson').read_text().splitlines()]
    assert len(rows) == 10
    assert 'path' not in rows[0]
    assert all('url' not in r for r in rows[1:])
    loader = yaml.safe_load((run/'dataset'/'loader.yaml').read_text())
    assert loader['path'] == str(Path(cfg['dataset']['images_dir']).resolve())
    assert all(loader[k] == '.' for k in ('train','val','test'))
    assert loader['c172_ndjson'] == str((run/'dataset'/'sampled.ndjson').resolve())
    assert set(x['split'] for x in rows[1:]) == {'train', 'val', 'test'}
    assert not any((run / 'dataset').rglob('*.txt'))
    assert not any((run / 'dataset').rglob('*.png'))
    assert len(sampled_boxes(run / 'dataset' / 'sampled.ndjson')) == 9
    (run/'config.resolved.yaml').write_text(yaml.safe_dump(cfg))
    report = generate_report(run)
    assert 'Methodology' in report.read_text() and 'Model Performance' in report.read_text()


def test_sampling_repeatability_and_reuse(sample):
    cfg, _, tmp = sample
    first = prepare_dataset(cfg, tmp/'a')
    second = prepare_dataset(cfg, tmp/'b')
    for split in ('train', 'val', 'test'):
        assert first['splits'][split]['files'] == second['splits'][split]['files']
    changed = deepcopy(cfg)
    changed['sampling']['sampling_seed'] = 2027
    reused = prepare_dataset(changed, tmp/'reuse', tmp/'a'/'dataset'/'manifest.json')
    for split in ('train', 'val', 'test'):
        assert first['splits'][split]['files'] == reused['splits'][split]['files']
    changed['sampling']['train_fraction'] = 1.0
    full = prepare_dataset(changed, tmp/'full')
    assert full['splits']['train']['sampled_count'] == 6
    assert len(full['splits']['val']['files']) == 3


def test_reject_cross_split_duplicates(sample):
    cfg, rows, tmp = sample
    rows[-1]['file'] = rows[1]['file']
    _write(cfg, rows)
    with pytest.raises(ValueError, match='Duplicate filename'):
        prepare_dataset(cfg, tmp/'bad')


def test_reject_invalid_box(sample):
    cfg, rows, tmp = sample
    rows[1]['annotations']['boxes'][0] = [0, .99, .5, .2, .1]
    _write(cfg, rows)
    with pytest.raises(ValueError, match='Box outside image'):
        prepare_dataset(cfg, tmp/'bad')


def test_reject_traversal_and_missing_png(sample):
    cfg, rows, tmp = sample
    rows[1]['file'] = '../foo.png'
    _write(cfg, rows)
    with pytest.raises(ValueError, match='outside configured images_dir'):
        prepare_dataset(cfg, tmp/'bad')
    rows[1]['file'] = 'missing.png'
    _write(cfg, rows)
    with pytest.raises(FileNotFoundError):
        prepare_dataset(cfg, tmp/'bad2')




def test_source_accepts_relative_and_absolute_paths_in_single_folder(sample):
    cfg, rows, tmp = sample
    source_dir = Path(cfg['dataset']['source_ndjson']).parent
    images_dir = Path(cfg['dataset']['images_dir'])
    rows[1]['file'] = str(images_dir / rows[1]['file'])  # absolute
    rows[2]['file'] = 'images/' + rows[2]['file']       # source-NDJSON-relative
    _write(cfg, rows)
    prepare_dataset(cfg, tmp/'mixed_paths')
    data = [json.loads(x) for x in (tmp/'mixed_paths'/'dataset'/'sampled.ndjson').read_text().splitlines()][1:]
    assert all('/' not in rec['file'] and '\\' not in rec['file'] for rec in data)

def test_reject_unlisted_image_or_allow_extra(sample):
    cfg, _, tmp = sample
    Image.new('RGB', (1280, 720)).save(Path(cfg['dataset']['images_dir'])/'extra.png')
    with pytest.raises(ValueError, match='inventory mismatch'):
        prepare_dataset(cfg, tmp/'bad')
    cfg['dataset']['strict_image_inventory'] = False
    assert prepare_dataset(cfg, tmp/'allowed')['splits']['train']['sampled_count'] == 3


def test_images_prefix_and_source_invariance(sample):
    cfg, rows, tmp = sample
    for r in rows[1:]:
        r['file'] = 'images/' + r['file']
    _write(cfg, rows)
    before = Path(cfg['dataset']['source_ndjson']).read_bytes()
    prepare_dataset(cfg, tmp/'prefix')
    assert Path(cfg['dataset']['source_ndjson']).read_bytes() == before


def test_manifest_reuse_detects_source_change(sample):
    cfg, rows, tmp = sample
    prepare_dataset(cfg, tmp/'a')
    rows[1]['annotations']['boxes'][0][1] = .4
    _write(cfg, rows)
    with pytest.raises(ValueError, match='Cannot reuse manifest'):
        prepare_dataset(cfg, tmp/'reuse', tmp/'a'/'dataset'/'manifest.json')


def test_direct_split_loader_reads_original_png_paths_and_in_memory_boxes(sample):
    cfg, _, tmp = sample
    prepare_dataset(cfg, tmp/'a')
    path = tmp/'a'/'dataset'/'sampled.ndjson'
    for split in ('train', 'val', 'test'):
        labels = load_split_labels(path, Path(cfg['dataset']['images_dir']), split)
        assert len(labels) == 3
        assert all(Path(label['im_file']).is_file() for label in labels)
        assert all(Path(label['im_file']).parent == Path(cfg['dataset']['images_dir']) for label in labels)
        assert all(label['bboxes'].shape == (1, 4) and label['cls'].shape == (1, 1) for label in labels)
    assert not list((tmp/'a').rglob('*.txt'))
    assert not list((tmp/'a').rglob('*.png'))


def test_native_training_kwargs_and_defaults(sample):
    from c172lab.training import _training_kwargs
    cfg, _, tmp = sample
    for mode, freeze in [('full',0), ('backbone_frozen',11), ('head_only',23)]:
        cfg['training']['mode'] = mode
        kwargs = _training_kwargs(cfg, tmp/'some_run')
        assert kwargs['data'].endswith('dataset/loader.yaml')
        assert kwargs['freeze'] == freeze
        assert kwargs['amp'] and kwargs['rect']
        assert kwargs['augmentations'] == []
        assert not kwargs['multi_scale']
        assert all(kwargs[k] == 0 for k in ('translate','scale','degrees','mosaic','mixup','cutmix'))
    assert cfg['training']['train_metrics_enabled'] is False


def test_config_rejects_geometry(sample):
    cfg, _, _ = sample
    cfg['augmentation']['translate'] = .1
    with pytest.raises(ValueError, match='translate'):
        validate_config(cfg)


def test_mock_train_uses_direct_loader_and_no_local_server(sample, monkeypatch):
    from contextlib import nullcontext
    import c172lab.training as training
    cfg, _, tmp = sample
    cfg['training']['mode'] = 'head_only'
    observed = {}

    class FakeModel:
        def __init__(self, weights):
            observed['weights'] = weights

        def add_callback(self, event, callback):
            pass

        def train(self, **kwargs):
            observed['args'] = kwargs
            assert Path(kwargs['data']).name == 'loader.yaml'
            assert kwargs['trainer'] is FakeTrainer
            loader = yaml.safe_load(Path(kwargs['data']).read_text())
            path = Path(loader['c172_ndjson'])
            observed['train_labels'] = len(load_split_labels(path, Path(loader['path']), 'train'))
            assert 'fraction' not in kwargs

    class FakeTrainer:
        pass

    monkeypatch.setattr(training, 'require_ultralytics', lambda: FakeModel)
    monkeypatch.setattr(training, 'ultralytics_components', lambda: (object, FakeTrainer, object))
    monkeypatch.setattr(training, '_ultralytics_file_logger', lambda run: nullcontext())
    completed = training.train(cfg, name='mock')
    assert completed.is_dir()
    assert observed['args']['freeze'] == 23
    assert observed['train_labels'] == 3
    assert json.loads((completed/'run_status.json').read_text())['status'] == 'completed'


def test_custom_dataset_trainer_and_validator_split_wiring(sample, monkeypatch):
    # Stand-in Ultralytics classes let us check constructor and split wiring
    # without downloading pretrained model weights or needing CUDA.
    import sys
    import types
    from c172lab.direct_loader import ultralytics_components
    cfg, _, tmp = sample
    prepare_dataset(cfg, tmp/'a')
    meta = yaml.safe_load((tmp/'a'/'dataset'/'loader.yaml').read_text())
    class DummyYOLODataset:
        def __init__(self, *args, **kwargs):
            self.data = kwargs['data']
            self.im_files = self.get_img_files(kwargs['img_path'])
            self.labels = self.get_labels()

    class DummyTrainer:
        def __init__(self):
            self.data = meta
            self.args = types.SimpleNamespace(imgsz=1280, rect=True, cache=False,
                    single_cls=False, task='detect', classes=None, fraction=1.0, split='val')
            self.model = types.SimpleNamespace(stride=__import__('numpy').array([8,16,32]))

    class DummyValidator(DummyTrainer):
        def __init__(self):
            super().__init__()
            self.stride = 32

    packages = {
        'ultralytics': types.ModuleType('ultralytics'),
        'ultralytics.data': types.ModuleType('ultralytics.data'),
        'ultralytics.data.dataset': types.ModuleType('ultralytics.data.dataset'),
        'ultralytics.models': types.ModuleType('ultralytics.models'),
        'ultralytics.models.yolo': types.ModuleType('ultralytics.models.yolo'),
        'ultralytics.models.yolo.detect': types.ModuleType('ultralytics.models.yolo.detect'),
        'ultralytics.utils': types.ModuleType('ultralytics.utils'),
    }
    packages['ultralytics.data.dataset'].YOLODataset = DummyYOLODataset
    packages['ultralytics.models.yolo.detect'].DetectionTrainer = DummyTrainer
    packages['ultralytics.models.yolo.detect'].DetectionValidator = DummyValidator
    packages['ultralytics.utils'].colorstr = str
    for name, module in packages.items():
        monkeypatch.setitem(sys.modules, name, module)
    ultralytics_components.cache_clear()
    try:
        _, Trainer, Validator = ultralytics_components()
        tr = Trainer()
        train_data = tr.build_dataset(meta['path'], mode='train', batch=2)
        val_data = tr.build_dataset(meta['path'], mode='val', batch=2)
        assert len(train_data.labels) == 3
        assert len(val_data.labels) == 3
        assert all(Path(lb['im_file']).name.startswith('train_') for lb in train_data.labels)
        assert all(Path(lb['im_file']).name.startswith('val_') for lb in val_data.labels)
        val = Validator()
        val.args.split = 'test'
        test_data = val.build_dataset(meta['path'], mode='val', batch=2)
        assert all(Path(lb['im_file']).name.startswith('test_') for lb in test_data.labels)
    finally:
        ultralytics_components.cache_clear()


def test_mock_cli_prepare(sample):
    from c172lab.cli import main
    cfg, _, tmp = sample
    file = tmp / 'cli.yaml'
    file.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    assert main(['prepare', '--config', str(file), '--name', 'cli_prepare']) == 0
    assert (tmp/'runs'/'cli_prepare'/'dataset'/'sampled.ndjson').exists()


def test_standalone_evaluation_passes_custom_validator(sample, monkeypatch):
    """Mocked model.val must use the same direct loader, never default TXT scanning."""
    import types
    import c172lab.evaluation as evaluation
    from c172lab.utils import write_json
    cfg, _, tmp = sample
    run = tmp / 'evaluated'
    prepare_dataset(cfg, run)
    (run / 'config.resolved.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
    (run / 'weights').mkdir(exist_ok=True)
    (run / 'weights' / 'best.pt').write_bytes(b'fake')
    seen = {}

    class FakeYOLO:
        def __init__(self, file):
            seen['weights'] = file

        def val(self, **kwargs):
            seen['kwargs'] = kwargs
            assert Path(kwargs['data']).name == 'loader.yaml'
            assert kwargs['split'] == 'test'
            assert kwargs['validator'] is FakeValidator
            result_box = types.SimpleNamespace(mp=.92, mr=.9, map50=.91, map75=.82, map=.78, f1=[.91])
            return types.SimpleNamespace(
                box=result_box,
                results_dict={'metrics/mAP50(B)': .91},
                curves_results=[],
                summary=lambda **_: [{'class': 'airspeed', 'mAP50': 0.91}],
            )

    class FakeValidator:
        pass

    monkeypatch.setattr(evaluation, 'require_ultralytics', lambda: FakeYOLO)
    monkeypatch.setattr(evaluation, 'ultralytics_components', lambda: (object, object, FakeValidator))
    dst = evaluation.evaluate(run, split='test', confirm_final_test=True)
    assert (dst/'summary.json').is_file()
    summary = json.loads((dst/'summary.json').read_text())
    assert summary['scalars']['map50_95'] == .78
    assert seen['kwargs']['validator'] is FakeValidator
