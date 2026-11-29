"""Keep the original K20 computation and replace one output with observed CV."""

from copy import deepcopy

import torch
from torch import nn

from bcep.contracts import require
from ebjd.sampling import differentiable_sample
from .fixed_k20_center import constant_velocity
from .model import (
    K, NATIVE_ATOL, NATIVE_RTOL, Student, _bridge_grid_sample, decode_student, student_noise,
    trajectory_terms,
)
from .train import _trajectory, _window_goals


class FixedCVStudent(Student):
    """Reuse the native forward with one query fixed outside the optimizer."""

    def __init__(self, native, slot):
        # Native initialization registers a single K20 Parameter. Keep its
        # values but put the CV row in a buffer so AdamW never touches it.
        nn.Module.__init__(self)
        require(type(slot) is int and 0 <= slot < K and native.queries.shape == (K, 32),
                'invalid fixed CV slot or native query shape')
        self.slot = slot
        queries = native.queries.detach()
        self.register_buffer('cv_query', queries[slot:slot+1].clone())
        self.trainable_queries = nn.Parameter(torch.cat((queries[:slot], queries[slot+1:])))
        self.personal = deepcopy(native.personal).requires_grad_(True)
        self.edge = deepcopy(native.edge).requires_grad_(True)
        self.latent = deepcopy(native.latent).requires_grad_(True)
        self.train(native.training)

    @property
    def queries(self):
        """The original order, including the fixed query needed by the head."""
        return torch.cat((self.trainable_queries[:self.slot], self.cv_query,
                          self.trainable_queries[self.slot:]))


def replace_slot(values, slot, replacement, *, dim=0):
    """Assemble the ordered output without in-place writes on the native graph."""
    require(0 <= dim < values.ndim and 0 <= slot < values.shape[dim],
            'invalid slot dimension or position')
    require(replacement.shape == values.shape[:dim] + values.shape[dim+1:],
            'replacement does not match the remaining dimensions')
    return torch.cat((values.narrow(dim, 0, slot), replacement.unsqueeze(dim),
                      values.narrow(dim, slot+1, values.shape[dim]-slot-1)), dim=dim)


def window_goals(assets, student, index, batch, *, input_grad):
    """Correct all native endpoints before inserting the observed CV endpoint."""
    with torch.no_grad():
        cv = constant_velocity(batch.observed[0], assets.split['dt'])
    goals20, key = _window_goals(assets, student, index, batch, input_grad=input_grad)
    final_goals = replace_slot(goals20, student.slot, cv[:, -1])
    return goals20, final_goals, cv, key


def window_paths(assets, student, batch, goals20, cv, key, *, seed, input_grad):
    """Decode the unchanged native-slot proposal, then replace the entire path."""
    paths20 = _trajectory(assets, batch, goals20, key, seed=seed, input_grad=input_grad)
    final_paths = replace_slot(paths20, student.slot, cv[None], dim=1)
    return paths20, final_paths


def sliced_trajectory(assets, batch, goals20, cv, slot, key, weights, chunk, *, seed):
    """Choose full 19+CV winners and replay their nonzero native cotangents."""
    require(1 <= chunk <= K, 'invalid native trajectory replay chunk')
    with torch.no_grad():
        context = assets.model.encode_context(batch.observed, batch.semantic_maps, batch.valid)
        noise = student_noise(key, batch.agent_ids[0], seed, device=goals20.device)
        full = decode_student(assets.model, context, goals20.detach(), noise)
    full.requires_grad_(True)
    final = replace_slot(full, slot, cv.detach()[None], dim=1)
    ma, ja = trajectory_terms(final, batch.future, batch.valid)
    loss = weights['MA'] * ma + weights['JA'] * ja
    cotangent, = torch.autograd.grad(loss, full)
    require(bool(torch.isfinite(cotangent).all()) and not bool(cotangent[:, slot].count_nonzero()),
            'full-K20 trajectory gradient is nonfinite or reaches the CV slot')

    bridge = assets.model.bridge
    map_sampler = bridge.denoiser.map_sampler
    bridge.denoiser.map_sampler = _bridge_grid_sample
    goal_gradient = torch.zeros_like(goals20)
    max_drift = 0.
    ddim_calls = 1
    try:
        for start in range(0, K, chunk):
            slots = slice(start, start+chunk)
            if not bool(cotangent[:, slots].count_nonzero()):
                continue
            proposal = goals20[slots].detach().requires_grad_(True)
            replay, _, _ = differentiable_sample(
                bridge, context, noise[:, slots], steps=20, checkpoint_steps=True,
                checkpoint_blocks=False, proposal_goals=proposal[None], proposal_eta=0.,
            )
            ddim_calls += 1
            native_slots = full.detach()[:, slots]
            torch.testing.assert_close(replay.detach(), native_slots, rtol=NATIVE_RTOL, atol=1e-5)
            torch.testing.assert_close(replay.detach()[..., -1, :], proposal.detach()[None],
                                       rtol=NATIVE_RTOL, atol=NATIVE_ATOL)
            max_drift = max(max_drift, float((replay.detach() - native_slots).abs().max()))
            gradient, = torch.autograd.grad(replay, proposal, cotangent[:, slots])
            goal_gradient[slots] = gradient
    finally:
        bridge.denoiser.map_sampler = map_sampler
    require(bool(torch.isfinite(goal_gradient).all()), 'nonfinite sliced endpoint gradient')
    return loss.detach(), ma.detach(), ja.detach(), goal_gradient, max_drift, ddim_calls
