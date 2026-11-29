"""Read only the previously sealed UNIV test predictions."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from bcep.contracts import require
from joint_flow_fourfold.report import read_csv

from .common import DOC, SEEDS, canonical_hash, digest, read
from .fixed_k20_eval import EXPLORATORY_SCOPE, _protocol, _read_shard, _source
from .fixed_k20_inputs import TEST, FrozenTestBaseline, open_exploratory_test_baseline
from .fixed_k20_univ_exploratory import RUN as PREVIOUS_RUN
from .interaction_run import _split


ARCHIVE = DOC.parent / 'fixed_k20_cv_followup_20261128'
SLOT = 3
WINDOWS, AGENTS = 947, 24334
DENSE_WINDOWS, DENSE_AGENTS = 907, 24099


def _archived_hash(ledger, name, source=None):
    key = f'univ_test/{name}'
    entry = ledger[key]
    require(digest(ARCHIVE / key) == entry['public_sha256'], f'archived UNIV artifact changed: {name}')
    if source is not None:
        require(digest(source) == entry['source_sha256'], f'original UNIV artifact changed: {name}')
    return entry['source_sha256']


@dataclass(frozen=True)
class AttributionCache:
    ref: FrozenTestBaseline
    prior: dict
    provenance: dict
    directory: Path
    rows: dict
    export_sha: str

    def read_window(self, ordinal, index):
        require(1 <= ordinal <= WINDOWS and self.ref.indices[ordinal-1] == index,
                'cache read must use the original window order and one-based ordinal')
        record = self.ref.split['records'][index]
        window = f'window_{ordinal:04d}'
        require(digest(record['path']) == record['sha256'], f'original test record changed: {window}')
        arrays = []
        for seed in self.ref.seeds:
            try:
                base, expected = _source(self.ref, self.ref.read_path, index, ordinal, seed, self.export_sha)
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f'unavailable or invalid sealed S16 cache: {window}, seed {seed}: {exc}') from exc
            try:
                row, hybrid = _read_shard(self.directory, expected, base, SLOT)
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f'unavailable or invalid sealed 19+1 cache: {window}, seed {seed}: {exc}') from exc
            require(row == self.rows[window, seed], f'changed 19+1 shard receipt: {window}, seed {seed}')
            arrays.append((seed, base, hybrid))
        return arrays


def open_cache():
    """Authenticate both record sets without launching export, repair or inference."""
    run = PREVIOUS_RUN
    test = run / 'test'
    directory = test / 'univ'
    ledger = read(ARCHIVE / 'ARTIFACT_SHA256.json')
    checks = {
        'RUN_CONFIG.json': run / 'RUN_CONFIG.json',
        'FROZEN_TEST.json': run / 'FROZEN_TEST.json',
        'COMPLETE.json': run / 'COMPLETE.json',
        'SCORE_RECEIPT.json': test / 'SCORE_RECEIPT.json',
        'ALL_PREDICTIONS_SEALED.json': test / 'ALL_PREDICTIONS_SEALED.json',
        'EXPORT_CONFIG.json': directory / 'EXPORT_CONFIG.json',
        'PREDICTION_HASHES.csv': directory / 'PREDICTIONS_FROZEN.json',
        'PER_SEED.csv': test / 'PER_SEED.csv',
        'PER_WINDOW.csv': test / 'PER_WINDOW.csv',
    }
    hashes = {name: _archived_hash(ledger, name, path) for name, path in checks.items()}
    freeze = read(checks['FROZEN_TEST.json'])
    prior = read(checks['SCORE_RECEIPT.json'])
    config = read(checks['RUN_CONFIG.json'])
    score_seal = read(checks['ALL_PREDICTIONS_SEALED.json'])
    manifest = read(checks['PREDICTION_HASHES.csv'])
    complete = read(checks['COMPLETE.json'])
    identity = freeze['folds']['univ']
    count = WINDOWS * len(SEEDS)
    require(config['fold'] == 'univ' and config['purpose'] == TEST
            and config['development_gate'] == 'FAIL' and freeze['development_gate'] == 'FAIL'
            and freeze['test_scope'] == EXPLORATORY_SCOPE
            and set(freeze['folds']) == {'univ'} and freeze['seeds'] == list(SEEDS)
            and identity['S0_epoch'] == config['S0_epoch'] == 16
            and identity['S0_sha256'] == config['S0_sha256']
            and identity['j_drop'] == config['j_drop'] == SLOT and identity['method'] == 'cv'
            and identity['config_sha256'] == freeze['config_sha256'] == prior['config_sha256']
            == score_seal['config_sha256'] == hashes['RUN_CONFIG.json'],
            'unexpected archived UNIV configuration')
    require(prior['status'] == complete['status'] == 'COMPLETE'
            and prior['identities'] == {'univ': identity} and prior['purpose'] == TEST
            and complete['score_receipt_sha256'] == hashes['SCORE_RECEIPT.json']
            and complete['test_freeze_sha256'] == hashes['FROZEN_TEST.json']
            and prior['prediction_seal_sha256'] == hashes['ALL_PREDICTIONS_SEALED.json']
            and prior['prediction_seal_unix'] == score_seal['seal_unix'] <= prior['first_truth_read_unix']
            and score_seal['folds']['univ']['seal_sha256'] == hashes['PREDICTION_HASHES.csv']
            and manifest['truth_reads'] == score_seal['truth_reads'] == 0
            and manifest['prediction_pairs'] == prior['prediction_pairs'] == len(manifest['rows']) == count,
            'archived UNIV seal or scoring receipt does not match')

    split, upstream_sha = _split('univ')
    require(upstream_sha == identity['upstream_sha256'] and canonical_hash(split) == identity['split_sha256'],
            'UNIV split no longer matches the archived identity')
    ref = open_exploratory_test_baseline(SimpleNamespace(fold='univ', split=split), identity, run)
    protocol = _protocol(ref, run, identity)
    export_sha = hashes['EXPORT_CONFIG.json']
    require(manifest['protocol'] == read(checks['EXPORT_CONFIG.json']) == protocol
            and manifest['export_sha256'] == export_sha,
            'archived UNIV prediction format or member order changed')
    counts = [len(split['members'][index]['agent_ids']) for index in ref.indices]
    dense = [n for n in counts if n >= 9]
    require((len(counts), sum(counts), len(dense), sum(dense)) ==
            (WINDOWS, AGENTS, DENSE_WINDOWS, DENSE_AGENTS),
            'unexpected frozen UNIV test population')

    published = read_csv(ARCHIVE / 'univ_test' / 'PREDICTION_HASHES.csv')
    require(len(published) == count, 'published prediction hashes have an unexpected population')
    for manifest_row, public_row in zip(manifest['rows'], published):
        require(all(str(manifest_row[key]) == public_row[key]
                    for key in ('seed', 'window', 'n', 'source_sha256', 'sha256')),
                'private and archived prediction hash entries differ')
    rows = {(row['window'], row['seed']): row for row in manifest['rows']}
    require(len(rows) == count, 'duplicate window/seed pair in 19+1 seal')
    provenance = dict(hashes=hashes, **ref.source_hashes,
                      split_sha256=identity['split_sha256'], S16_sha256=identity['S0_sha256'])
    return AttributionCache(ref, prior, provenance, directory, rows, export_sha)
