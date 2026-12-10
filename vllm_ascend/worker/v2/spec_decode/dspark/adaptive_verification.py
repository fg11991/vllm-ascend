# SPDX-License-Identifier: Apache-2.0
"""Ascend confidence repair and diagnostics for vLLM adaptive verification."""

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdaptiveVerificationManager

from vllm_ascend import envs as envs_ascend
from vllm_ascend.worker.v2.spec_decode.dspark.av_config import adaptive_verification_enabled
from vllm_ascend.worker.v2.spec_decode.dspark.av_log import AVLogger

# A smaller measured spread does not justify an extra trim decision.
_FLAT_COST_TOLERANCE_MS = 1.0


def adapt_adaptive_verification_manager(
    manager: AdaptiveVerificationManager | None, vllm_config: VllmConfig
) -> "AdaptiveVerificationManager | AscendAdaptiveVerificationManager | None":
    """Decorate the manager only after upstream has validated the real backends."""
    if manager is None or not adaptive_verification_enabled(vllm_config):
        return manager
    return AscendAdaptiveVerificationManager(manager)


class AscendAdaptiveVerificationManager:
    def __init__(self, manager: AdaptiveVerificationManager) -> None:
        self._manager = manager
        self._untrusted_rows = 0
        device = manager.req_states.device
        max_num_reqs = manager.req_states.max_num_reqs
        # v0.34's manager owns the copy streams, budget buffers and host counts.
        self._manager._confidence_probs.fill_(1.0)
        # [rows repaired, steps whose leading confidence row moved]. Accumulated
        # on device with device ops, then staged through pinned memory exactly
        # like the confidence table itself, so no step pays a synchronisation to
        # count them -- see _accumulate_health for why a blocking read of these
        # two integers is expensive out of all proportion to their size.
        self._health = CpuGpuBuffer(2, dtype=torch.int64, device=device)
        self._health_event = torch.cuda.Event(blocking=True)
        # Steps covered by the copy currently in flight; 0 means none.
        self._health_in_flight = 0
        self._health_steps = 0
        # The reported per-request capacities travel the same way, for the same
        # reason: they are the other thing a logging step used to read back
        # mid-pipeline. Only the pinned host half is used -- the device side of
        # this pair is _batch_draft_capacity, which the inherited budget owns.
        self._capacity_stage = CpuGpuBuffer(max_num_reqs, dtype=torch.int32, device=device)
        self._capacity_event = torch.cuda.Event(blocking=True)
        # Requests covered by the copy currently in flight; 0 means none.
        self._capacity_in_flight = 0
        # NaN compares unequal to everything, so the first step counts as moved.
        self._last_row = torch.full((self.num_speculative_steps,), float("nan"), dtype=torch.float32, device=device)

        self._log = AVLogger(lane="upstream", interval=envs_ascend.VLLM_ASCEND_DSPARK_EAGER_AV_LOG_INTERVAL)

    def __getattr__(self, name: str):
        return getattr(self._manager, name)

    def record_confidences(self, confidence_probs, input_batch) -> None:
        raw = confidence_probs[: input_batch.num_reqs].detach().float()
        if envs_ascend.VLLM_ASCEND_DSPARK_AV_TP_BROADCAST:
            # The confidence head's own buffer may alias this view.
            raw = get_tp_group().broadcast(raw.clone(), src=0)
        self._accumulate_health(raw)
        current = torch.nan_to_num(raw, nan=1.0, posinf=1.0, neginf=1.0)
        self._manager.record_confidences(current, input_batch)

    def _accumulate_health(self, raw) -> None:
        """Count repaired rows and whether the signal moved, without syncing.

        Two things need watching and neither may cost a copy per step:

        - Non-finite rows, because one of them collapses the batch's budget.
        - Whether the confidence is still being recomputed at all. Under graph
          the op is only recomputed per replay if it was traced into the
          captured draft graph; left out, every replay skips it and the buffer
          freezes at its pre-capture value. Trimming is only a policy, so the
          tokens stay byte-identical to a fixed-K run while every budget is
          decided on numbers that stopped moving -- invisible to any output
          comparison, and visible here as a row that never changes.

        Both accumulate into one device tensor with device ops, and the pair
        leaves the device the way the confidence table does: a copy enqueued
        without blocking, read a window later once it has landed.

        That staging is the whole point. These are two integers, but reading
        them with a blocking copy waits for every kernel already queued ahead of
        it -- and this runs before ``_record_async``, right after the step's
        draft and confidence forward went in. Async scheduling and this lane's
        own double buffer both work to keep the host that far ahead of the
        device, so a blocking read hands all of it back at once: about one
        decode step, tens of milliseconds at TP=4 on 27B, for sixteen bytes. It
        would also be the one place the host waits on the drafter it just
        launched, which is exactly what ``_record_async`` is built to avoid.

        The price is that each line's health numbers describe the previous
        window rather than the one just closed, and the first line carries none.
        For "did the signal move over the last N steps" that is immaterial.
        """
        if not raw.numel():
            return
        self._health_steps += 1
        self._health.gpu[0] += (~torch.isfinite(raw)).any(dim=1).sum()
        self._health.gpu[1] += (raw[0] != self._last_row).any()
        self._last_row.copy_(raw[0])
        if not self._log.sampling():
            return
        # The copy being read here was enqueued a whole window ago, so it has
        # long since landed and the wait is free -- the same bargain
        # _record_async strikes with its two-step-old event.
        if self._health_in_flight:
            with gpu_sync_allowed():
                self._health_event.synchronize()
            repaired, moved = (int(v) for v in self._health.np)
            self._untrusted_rows += repaired
            self._log.note_confidence_steps(moved=moved, steps=self._health_in_flight)
        self._health.copy_to_cpu()
        self._health_event.record()
        # Stream-ordered behind the copy, so it clears counters already read.
        self._health.gpu.zero_()
        self._health_in_flight, self._health_steps = self._health_steps, 0

    def _stage_capacities(self, num_reqs: int) -> list[int] | None:
        """Return the previous window's capacities and enqueue this window's.

        Called only on a logging step, so the copy being read was enqueued a
        whole window ago and has landed. Reading the one enqueued here instead
        would block on the budget kernels just launched -- the same queue drain
        _accumulate_health describes, and on the same steps, so leaving either
        one blocking keeps the whole stall.

        Copies straight into the pinned host half: the device-side source is
        ``_batch_draft_capacity``, written in place by the inherited budget.
        """
        previous = None
        if self._capacity_in_flight:
            with gpu_sync_allowed():
                self._capacity_event.synchronize()
            previous = self._capacity_stage.np[: self._capacity_in_flight].tolist()
        self._capacity_stage.cpu[:num_reqs].copy_(self._batch_draft_capacity[:num_reqs], non_blocking=True)
        self._capacity_event.record()
        self._capacity_in_flight = num_reqs
        return previous

    def note_graph_mode(self, cg_mode: CUDAGraphMode) -> None:
        """Report the cudagraph mode the runner dispatched this step under."""
        self._log.note_graph_mode(cg_mode)

    def set_initial_cost_curves(self, samples):
        self._manager.set_initial_cost_curves(samples)
        self._report_cost_table(samples)

    def _report_cost_table(self, samples) -> None:
        """Print the measured verify curve, because it decides what comes next.

        Whether trimming can pay is not a property of the trimming logic: it is
        whether a smaller Q lands in a cheaper graph. A curve that is flat in Q
        means no choice of budget changes step time, so the controller has
        nothing to optimise however good its confidence is. Printing it turns
        that from an assumption into a number.
        """
        draft_ms, verify_ms = self.cost_tables
        measured = sorted({int(s.num_target_tokens) for s in samples})
        measured = [q for q in measured if q < len(verify_ms)]
        if not measured:
            logger.warning("[DSPARK-EAGER-AV/upstream] cost table: profiling produced no samples")
            return
        points = ", ".join(f"Q={q}:{verify_ms[q]:.2f}ms" for q in measured)

        # Only the reachable range can inform a decision. This service can present
        # at most max_num_seqs * (num_spec + 1) verification tokens, and a Q above
        # the capture limit leaves the graph entirely -- a step change that says
        # "stay captured", not "trim to a cheaper bucket". Reporting the spread
        # over every profiled point, including Q values this configuration will
        # never see, makes a flat reachable range look like a steep curve.
        reachable_max = min(
            self.req_states.max_num_reqs * (self.num_speculative_steps + self.num_bonus_tokens),
            self._cudagraph_limit or len(verify_ms) - 1,
        )
        reachable = [q for q in measured if q <= reachable_max]
        if len(reachable) < 2:
            logger.warning(
                "[DSPARK-EAGER-AV/upstream] cost table (%d samples, graph_limit=%d): %s | "
                "only %d profiled point(s) at or below the reachable Q=%d, so the curve says "
                "nothing about trimming here",
                len(samples),
                self._cudagraph_limit,
                points,
                len(reachable),
                reachable_max,
            )
            return
        spread = verify_ms[reachable[-1]] - verify_ms[reachable[0]]
        # What share of a step trimming can even reach. The budget only changes
        # how many tokens are verified: the drafter runs all K positions for
        # every request whatever the budget says, because the confidences the
        # budget is computed from are produced by that same drafting. So the
        # draft cost and the verify curve's own floor are both fixed, and the
        # spread is the whole of what any trimming policy could win. Printing
        # the ratio keeps "the feature is only worth a few percent" from being
        # read as "the feature is not working".
        reach = ""
        batch = self.req_states.max_num_reqs
        if batch < len(draft_ms):
            full_step = float(draft_ms[batch]) + float(verify_ms[reachable[-1]])
            if full_step > 0:
                reach = (
                    f" | draft@B={batch}:{draft_ms[batch]:.2f}ms, verify floor="
                    f"{verify_ms[reachable[0]]:.2f}ms, so trimming can reach at most "
                    f"{100.0 * spread / full_step:.0f}% of a draft+verify step"
                )
        verdict = (
            "flat: trimming cannot pay at this scale, and declining to trim is the correct decision"
            if abs(spread) < _FLAT_COST_TOLERANCE_MS
            else "varies with Q, so a smaller budget can land in a cheaper bucket"
        )
        logger.warning(
            "[DSPARK-EAGER-AV/upstream] cost table (%d samples, graph_limit=%d): %s | "
            "reachable Q<=%d spread=%.2fms (%s)%s",
            len(samples),
            self._cudagraph_limit,
            points,
            reachable_max,
            spread,
            verdict,
            reach,
        )

    def reallocate_drafts(self, req_ids, idx_mapping):
        """Upstream reallocation, then report the step it just decided.

        This is the only point where a whole step's decision is known: the
        budget comes from ``get_num_tokens`` earlier in the step, and the
        per-request split is produced by the device top-k inside the inherited
        call. Reporting from ``get_num_tokens`` instead would have to carry the
        previous step's split, so the line would mix two steps.

        The split is only readable by copying it back, so ask ``sampling()``
        first -- it is true exactly on the steps that print -- and skip the copy
        on every other step. On the steps that do print, the copy is enqueued
        without blocking and collected a window later; see ``_stage_capacities``
        for why reading it immediately was the expensive half of this line.
        ``_batch_budget`` is read before the inherited call consumes it.
        """
        sampling = self._log.sampling()
        num_drafts_per_req, num_non_draft_tokens_per_req, draft_budget = self._batch_budget
        scheduled_drafts = sum(num_drafts_per_req.values())
        verify_tokens = sum(num_non_draft_tokens_per_req.values()) + draft_budget

        result = self._manager.reallocate_drafts(req_ids, idx_mapping)

        self._log.record(
            num_reqs=len(req_ids),
            scheduled_drafts=scheduled_drafts,
            admitted_drafts=draft_budget,
            verify_tokens=verify_tokens,
            capacities=self._stage_capacities(len(req_ids)) if sampling else None,
            untrusted_rows=self._untrusted_rows,
        )
        self._untrusted_rows = 0
        return result
