"""Frozen, observation-only K20 inference with one selected student per scene."""

from dataclasses import dataclass

import torch

from bcep.contracts import require
from .fixed_cv_student import FixedCVStudent, window_goals, window_paths


FIXED, DENSE = 'fixed19plus1', 'epoch12'
THRESHOLD, CV_SLOT = 9, 3


def observed_route(batch):
    """Select a model using only the valid people in the observed window."""
    require(batch.observed.ndim == 4 and batch.observed.shape[0] == 1
            and batch.observed.shape[-2:] == (8, 2)
            and batch.valid.shape == batch.observed.shape[:2],
            'expect one observed window and its observation mask')
    n = int(batch.valid.sum())
    require(n > 0 and n == len(batch.agent_ids[0]), 'observation mask and person list differ')
    return (DENSE if n >= THRESHOLD else FIXED), n


@dataclass(frozen=True)
class PreparedWindow:
    source: str
    batch: object
    student: FixedCVStudent
    goals20: torch.Tensor
    final_goals: torch.Tensor
    cv: torch.Tensor
    key: str


class FrozenUNIVRouter:
    """Run the chosen complete native student, bridge and fixed CV replacement."""

    def __init__(self, assets, students):
        require(assets.fold == 'univ' and students and set(students) <= {FIXED, DENSE}
                and all(student.slot == CV_SLOT for student in students.values()),
                'UNIV frozen router requires the selected students with CV at slot 3')
        self.assets = assets
        self.students = {key: student.eval().requires_grad_(False) for key, student in students.items()}

    @torch.no_grad()
    def prepare(self, index, observed):
        """Compute endpoints for the selected branch once before decoding a seed."""
        source, n = observed_route(observed)
        require(source in self.students and len(observed.agent_ids[0]) == n and bool(observed.valid.all()),
                'the original bridge requires the packed valid observed people and selected student')
        student = self.students[source]
        batch = observed.to(self.assets.device)
        goals20, final_goals, cv, key = window_goals(
            self.assets, student, index, batch, input_grad=False)
        return PreparedWindow(source, batch, student, goals20, final_goals, cv, key)

    @torch.no_grad()
    def decode(self, prepared, seed):
        """Decode the sole selected branch with the original seed and 20-slot noise."""
        native, final = window_paths(self.assets, prepared.student, prepared.batch,
                                     prepared.goals20, prepared.cv, prepared.key, seed=seed,
                                     input_grad=False)
        slot = CV_SLOT
        require(torch.equal(native[:, :slot], final[:, :slot])
                and torch.equal(native[:, slot+1:], final[:, slot+1:])
                and torch.equal(final[0, slot], prepared.cv),
                'CV must replace one whole trajectory and preserve all retained slots')
        return final[0], prepared.final_goals

    def predict(self, index, observed, seed):
        """Public inference entry for one observed window and seed."""
        prepared = self.prepare(index, observed)
        paths, goals = self.decode(prepared, seed)
        return paths, goals, prepared.source


def load_router(assets, native, identity, *, live_branches=(FIXED, DENSE)):
    """Load strict frozen student states without executing any prediction."""
    from bcep.contracts import digest

    require(live_branches and set(live_branches) <= {FIXED, DENSE}
            and identity['S0_epoch'] == 16 and identity['final_epoch'] == 12
            and digest(identity['S0_checkpoint']) == identity['S0_sha256']
            and digest(identity['final_checkpoint']) == identity['final_sha256'],
            'the router requires the locked S16 and epoch-12 checkpoints')
    students = {source: FixedCVStudent(native, CV_SLOT).to(assets.device) for source in live_branches}
    if DENSE in students:
        saved = torch.load(identity['final_checkpoint'], map_location='cpu', weights_only=False)
        require(saved['completed_epoch'] == 12, 'route candidate must be the full epoch 12')
        students[DENSE].load_state_dict(saved['student'], strict=True)
    return FrozenUNIVRouter(assets, students)
