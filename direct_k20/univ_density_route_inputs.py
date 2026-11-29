"""Authenticate the frozen UNIV model pair and existing trajectory caches."""

from dataclasses import dataclass
from pathlib import Path

from bcep.contracts import require
from joint_flow_fourfold.report import public_metadata

from .common import SEEDS, canonical_hash, digest, read, window_key
from .fixed_cv_student_eval import _historical_cv, _read_shard, _verified_dev
from .fixed_cv_student_run import DOC as MAIN_ARCHIVE, RUN as MAIN_RUN
from .fixed_k20_eval import _array_sha, _read_shard as _read_old_shard
from .group_slot_recombination.data import DevelopmentCache, dev_reference
from .univ_cv_attribution_cache import ARCHIVE as OLD_TEST_ARCHIVE, open_cache


MAIN_COMMIT = '65374df20e8a2efd5381fd8aafac67d64c5066fe'
OLD_TEST_COMMIT = '8f40189270ac40bf112422ea674486fdfb7d5e96'
FOLD = 'univ'
DEV = 'selection_dev'
TEST = 'heldout_confirmation'
SLOT = 3
THRESHOLD = 9
TEST_SCOPE = 'exploratory_univ_density_route'


def _archive_match(path, key, ledger):
    archived = MAIN_ARCHIVE / key
    require(digest(archived) == ledger[key] and public_metadata(read(path)) == read(archived),
            f'frozen main experiment artifact differs from the fixed archive: {key}')


def _check_member(ref, index, seed, ordinal):
    require(seed in ref.seeds and ref.indices[ordinal-1] == index, 'unknown frozen window or seed')
    record = ref.split['records'][index]
    require(digest(record['path']) == record['sha256'], f'original observation record changed: {ordinal}')


@dataclass(frozen=True)
class DevelopmentInputs:
    ref: object
    identity: dict
    identity_hashes: dict
    prior: dict
    ordinals: dict
    native: DevelopmentCache
    old_cv: object
    tuned_directory: Path
    tuned_rows: dict

    def read_base(self, index, seed):
        ordinal = self.ordinals[index]
        _check_member(self.ref, index, seed, ordinal)
        native = self.native.read_path(index)
        return self.old_cv.get(self.ref, index, ordinal, seed, native)

    def read_new(self, index, seed):
        ordinal = self.ordinals[index]
        _check_member(self.ref, index, seed, ordinal)
        record = self.tuned_rows[index, seed]
        fields = ('file', 'seed', 'window', 'n', 'member_sha256', 'export_sha256',
                  'source_sha256', 'fixed19plus1_sha256')
        receipt, paths = _read_shard(self.tuned_directory, {key: record[key] for key in fields})
        require(receipt == record, 'epoch 12 development trajectory differs from its seal')
        return paths


@dataclass(frozen=True)
class TestInputs:
    ref: object
    identity: dict
    identity_hashes: dict
    prior: dict
    ordinals: dict
    old_cv: object

    def read_base(self, index, seed):
        ordinal = self.ordinals[index]
        _check_member(self.ref, index, seed, ordinal)
        record = self.old_cv.rows[f'window_{ordinal:04d}', seed]
        n = len(self.ref.split['members'][index]['agent_ids'])
        require(record['n'] == n and record['member_sha256'] == window_key(self.ref.split, index)
                and record['export_sha256'] == self.old_cv.export_sha
                and record['file'] == f'seed_{seed}/{ordinal:04d}.npz',
                'historical CV test shard does not match the observed members and seed')
        base = self.ref.read_path(index, seed)
        require(_array_sha(base) == record['source_sha256'],
                'archived native S16 trajectories differ from the old fixed CV seal')
        receipt, paths = _read_old_shard(self.old_cv.directory, record, base, SLOT)
        require(receipt == record, 'fixed 19+1 test trajectory differs from its seal')
        return paths


def prepare_development():
    """Read only development provenance and lock both checkpoint identities."""
    ledger = read(MAIN_ARCHIVE / 'ARTIFACT_SHA256.json')
    config_path = MAIN_RUN / 'RUN_CONFIG.json'
    training_path = MAIN_RUN / FOLD / 'TRAINING_COMPLETE.json'
    directory = MAIN_RUN / 'dev' / FOLD
    score_path, scored = _verified_dev(MAIN_RUN, FOLD)
    for path, key in ((config_path, 'RUN_CONFIG.json'),
                      (training_path, f'{FOLD}/TRAINING_COMPLETE.json'),
                      (score_path, f'dev/{FOLD}/SCORE_RECEIPT.json'),
                      (directory / 'EXPORT_CONFIG.json', f'dev/{FOLD}/EXPORT_CONFIG.json')):
        _archive_match(path, key, ledger)

    config, trained = read(config_path), read(training_path)
    protocol = scored['protocol']
    identity = protocol['identity']
    original = config['inputs'][FOLD]
    require(all(identity[name] == value for name, value in original.items())
            and identity['phase'] == 'dev' and identity['final_epoch'] == trained['completed_epochs'] == 12
            and identity['S0_epoch'] == 16 and identity['j_drop'] == SLOT
            and trained['identity']['S0_sha256'] == identity['S0_sha256']
            and trained['status'] == 'COMPLETE' and trained['fold'] == FOLD and trained['frozen_unchanged']
            and trained['identity']['slot'] == SLOT
            and trained['identity']['config_sha256'] == canonical_hash(original | dict(config_sha256=digest(config_path)))
            and scored['decision']['passed'] is False,
            'the independent route must retain the original failed UNIV dev decision and candidate')
    require(digest(identity['S0_checkpoint']) == identity['S0_sha256']
            and digest(identity['final_checkpoint']) == identity['final_sha256'] == trained['final_sha256']
            and trained['final_checkpoint'] == identity['final_checkpoint']
            and digest(training_path) == identity['training_receipt_sha256'],
            'the original student or epoch 12 checkpoint changed')

    ref = dev_reference(FOLD, MAIN_RUN)
    native = DevelopmentCache(ref, MAIN_RUN)
    require(ref.purpose == DEV and len(ref.indices) == 622 and ref.seeds == [SEEDS[0]]
            and sum(len(ref.split['members'][i]['agent_ids']) >= THRESHOLD for i in ref.indices) == 61
            and canonical_hash(ref.split) == identity['split_sha256']
            and ref.identity['S0_sha256'] == identity['S0_sha256']
            and ref.source_hashes == protocol['original_sources']
            and native.identity == identity['dev_path_cache'],
            'the sealed development cohort or base prediction identity differs')
    old_cv = _historical_cv(ref)
    export_path = directory / 'EXPORT_CONFIG.json'
    export_sha = digest(export_path)
    seal_path = directory / 'PREDICTIONS_FROZEN.json'
    seal = read(seal_path)
    public_seal_key = f'dev/{FOLD}/PREDICTION_SEAL_RECEIPT.json'
    public_seal = MAIN_ARCHIVE / public_seal_key
    require(digest(public_seal) == ledger[public_seal_key]
            and read(public_seal)['source_sha256'] == digest(seal_path)
            and seal['protocol'] == read(export_path) == protocol
            and protocol['ordered_members_sha256'] == canonical_hash(
                [ref.split['members'][index] for index in ref.indices])
            and protocol['archived_fixed_cv_sha256'] == old_cv.seal_sha
            and protocol['K'] == protocol['bridge_slots'] == 20 and protocol['frames'] == 12
            and protocol['ddim_steps'] == 20 and protocol['eta'] == 0.
            and protocol['seeds'] == list(ref.seeds) and seal['truth_reads'] == 0
            and seal['windows'] == seal['pairs'] == len(seal['rows']) == len(ref.indices),
            'epoch 12 development predictions are not sealed with the original alignments')
    rows, ordinals = {}, {}
    for ordinal, (index, row) in enumerate(zip(ref.indices, seal['rows']), 1):
        require(row['seed'] == SEEDS[0] and row['window'] == f'window_{ordinal:04d}'
                and row['n'] == len(ref.split['members'][index]['agent_ids'])
                and row['member_sha256'] == window_key(ref.split, index)
                and row['file'] == f'seed_{SEEDS[0]}/{ordinal:04d}.npz'
                and row['export_sha256'] == export_sha,
                'an epoch 12 development prediction has changed member order or slot seed')
        ordinals[index], rows[index, SEEDS[0]] = ordinal, row

    old_ledger = read(OLD_TEST_ARCHIVE / 'ARTIFACT_SHA256.json')
    old_keys = ('RUN_CONFIG.json', 'FROZEN_TEST.json', 'EXPORT_CONFIG.json', 'PREDICTION_HASHES.csv')
    old_test = {}
    for name in old_keys:
        key = 'univ_test/' + name
        entry = old_ledger[key]
        require(digest(OLD_TEST_ARCHIVE / key) == entry['public_sha256'],
                'fixed old test configuration or prediction checksum table changed')
        old_test[name] = entry['source_sha256']
    hashes = dict(main_commit=MAIN_COMMIT, old_test_commit=OLD_TEST_COMMIT,
                  S16_sha256=identity['S0_sha256'], epoch12_sha256=identity['final_sha256'],
                  split_sha256=identity['split_sha256'], upstream_manifest_sha256=identity['upstream_sha256'],
                  main_run_config_sha256=digest(config_path), epoch12_training_sha256=digest(training_path),
                  original_development_passed=False, original_development_score_sha256=digest(score_path),
                  epoch12_dev_export_sha256=export_sha, epoch12_dev_seal_sha256=digest(seal_path),
                  old_cv_dev_seal_sha256=old_cv.seal_sha, old_fixed_test_source_sha256=old_test)
    return DevelopmentInputs(ref, identity, hashes, scored, ordinals, native, old_cv, directory, rows)


def open_test(dev, run):
    """Open the old test cache only after the independent route is frozen."""
    run = Path(run)
    path = run / 'FROZEN_TEST.json'
    gate = read(path)
    replay = run / 'dev' / 'SCORE_RECEIPT.json'
    check = run / 'DEV_REPLAY_CHECK.json'
    require(gate['dev_score_sha256'] == digest(replay)
            and gate['dev_replay_sha256'] == digest(check) and read(check)['passed'] is True
            and read(replay)['status'] == 'COMPLETE'
            and gate['config_sha256'] == digest(run / 'RUN_CONFIG.json')
            and gate['split_purpose'] == TEST and gate['folds'] == [FOLD]
            and gate['seeds'] == list(SEEDS) and gate['threshold'] == THRESHOLD
            and gate['j_drop'] == SLOT and gate['scope'] == TEST_SCOPE,
            'test cache access must follow the separately frozen UNIV route and development replay')
    old = open_cache()
    ref = old.ref
    require(ref.identity['S0_sha256'] == dev.identity['S0_sha256']
            and canonical_hash(ref.split) == dev.identity['split_sha256']
            and all(old.provenance['hashes'][name] == value
                    for name, value in dev.identity_hashes['old_fixed_test_source_sha256'].items()),
            'fixed test predictions must match the frozen S16, split and checksums')
    return TestInputs(ref, dev.identity, old.provenance, old.prior,
                      {index: ordinal for ordinal, index in enumerate(ref.indices, 1)}, old)
