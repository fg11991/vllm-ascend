# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests. Also runnable with --noconftest outside an NPU install.

Only vLLM device infrastructure is stubbed; policy, manager methods and their
CPU/device tensor copies execute the production source with real CPU torch.
"""

import importlib.util
import logging
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
PKG = "vllm_ascend.worker.v2.spec_decode.dspark"


def load(monkeypatch, name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def av_logger_class(monkeypatch):
    module = types.ModuleType("vllm.logger")
    # Keep CPU log capture independent of vLLM's non-propagating logger.
    module.logger = logging.getLogger(__name__)
    monkeypatch.setitem(sys.modules, "vllm.logger", module)
    return load(monkeypatch, f"{PKG}.av_log", "vllm_ascend/worker/v2/spec_decode/dspark/av_log.py").AVLogger


def test_av_logger_emits_once_per_interval(av_logger_class, caplog):
    log = av_logger_class(lane="upstream", interval=3)
    with caplog.at_level(logging.WARNING):
        for _ in range(7):
            log.record(num_reqs=2, scheduled_drafts=8, admitted_drafts=4, verify_tokens=6, capacities=[3, 1])
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 3  # step 1, then steps 4 and 7 close each interval
    assert "[DSPARK-EAGER-AV/upstream]" in lines[0]
    assert "kept=50.0%" in lines[0]
    assert "last_caps=[3, 1]" in lines[0]
    assert "3 steps" in lines[1] and "trimmed_steps=3/3" in lines[1]


def test_av_logger_always_reports_a_run_shorter_than_one_interval(av_logger_class, caplog):
    """A short run must still produce a data line, not only the banner.

    The whole-network gate compares a lane against the fixed-K baseline over a
    few dozen decode steps. With the serve-oriented interval that is under one
    window, so without this the run would finish having logged only the
    construction banner -- which proves the manager exists, not that it ever
    trimmed. Equal output would then say nothing about the trimmed path.
    """
    log = av_logger_class(lane="upstream", interval=50)
    with caplog.at_level(logging.WARNING):
        for _ in range(4):
            log.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=3, verify_tokens=4)
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1
    assert "1 steps" in messages[0]
    assert "kept=42.9%" in messages[0]


def test_av_logger_reports_which_graph_each_step_earned(av_logger_class, caplog):
    """A match under a graph mode does not say a graph ran.

    A trimmed batch matches no uniform descriptor and falls back by design, and
    at a few dozen decode steps the wall clock cannot separate a replayed graph
    from one that was captured and never entered. So the line has to say.
    """
    log = av_logger_class(lane="upstream", interval=3)
    with caplog.at_level(logging.WARNING):
        log.note_graph_mode(SimpleNamespace(name="FULL"))
        log.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=7, verify_tokens=8)
        for _ in range(2):
            log.note_graph_mode(SimpleNamespace(name="NONE"))
            log.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=3, verify_tokens=4)
        log.note_graph_mode(SimpleNamespace(name="FULL"))
        log.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=7, verify_tokens=8)
    first, second = (r.getMessage() for r in caplog.records)
    assert "graph=FULL=1" in first
    # The window that closed next held two fallbacks and one replay.
    assert "graph=FULL=1,NONE=2" in second
    # Counts reset with the window, so the second line does not re-report the first.
    log2 = av_logger_class(lane="upstream", interval=1)
    with caplog.at_level(logging.WARNING):
        log2.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=7, verify_tokens=8)
    assert "graph=" not in caplog.records[-1].getMessage()


def test_av_logger_separates_a_live_confidence_from_a_frozen_one(av_logger_class, caplog):
    """The one failure mode no output comparison can see.

    If the confidence op is not traced into the captured draft graph, every
    replay skips it and the buffer stays at its pre-capture value. Trimming is
    only a policy, so the rejection sampler stays correct and the tokens are
    byte-identical to a fixed-K run -- while every budget is decided on numbers
    that stopped moving. So the line reports how often the signal moved, and as
    n/N rather than a flag: the caller counts on device, because a copy per step
    to measure this would cost more than the thing being measured.
    """
    log = av_logger_class(lane="upstream", interval=4)
    with caplog.at_level(logging.WARNING):
        log.note_confidence_steps(moved=50, steps=50)
        log.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=4, verify_tokens=5)
    assert "conf_moved=50/50" in caplog.records[-1].getMessage()

    frozen = av_logger_class(lane="upstream", interval=4)
    with caplog.at_level(logging.WARNING):
        frozen.note_confidence_steps(moved=0, steps=50)
        frozen.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=4, verify_tokens=5)
    assert "conf_moved=0/50" in caplog.records[-1].getMessage()

    # A lane that never reports one must not grow an empty field.
    silent = av_logger_class(lane="upstream", interval=1)
    with caplog.at_level(logging.WARNING):
        silent.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=7, verify_tokens=8)
    assert "conf_moved" not in caplog.records[-1].getMessage()


def test_av_logger_forgets_confidence_counts_between_windows(av_logger_class, caplog):
    # Carrying them over would report a stale window's totals against the next
    # window's steps, which is how a frozen buffer would look live again.
    log = av_logger_class(lane="upstream", interval=1)
    with caplog.at_level(logging.WARNING):
        log.note_confidence_steps(moved=3, steps=3)
        log.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=4, verify_tokens=5)
        log.record(num_reqs=1, scheduled_drafts=7, admitted_drafts=4, verify_tokens=5)
    first, second = (r.getMessage() for r in caplog.records)
    assert "conf_moved=3/3" in first
    assert "conf_moved" not in second


def test_av_logger_counts_the_steps_that_carried_prefill(av_logger_class, caplog):
    """Make the graph field explain itself.

    Under FULL_DECODE_ONLY a mixed batch dispatches to NONE by definition, so a
    window with NONE in it needs a reason, and the reason is available for free:
    a pure decode step verifies one bonus token per request plus the admitted
    drafts, so anything beyond that is prefill sharing the batch. Without this
    the count of NONE steps can only be attributed by doing the subtraction by
    hand against verify_tokens.
    """
    # The first step always emits on its own, so the window under test is the
    # three that follow it.
    log = av_logger_class(lane="upstream", interval=3)
    with caplog.at_level(logging.WARNING):
        # Pure decode: one bonus token per request on top of the drafts.
        log.record(num_reqs=2, scheduled_drafts=14, admitted_drafts=8, verify_tokens=10)
        log.record(num_reqs=2, scheduled_drafts=14, admitted_drafts=8, verify_tokens=10)
        # Prefill riding along: more tokens than the verify width accounts for.
        log.record(num_reqs=2, scheduled_drafts=14, admitted_drafts=8, verify_tokens=74)
        log.record(num_reqs=2, scheduled_drafts=14, admitted_drafts=8, verify_tokens=10)
    opening, window = (r.getMessage() for r in caplog.records)
    assert "prefill_steps" not in opening
    assert "prefill_steps=1" in window

    quiet = av_logger_class(lane="upstream", interval=1)
    with caplog.at_level(logging.WARNING):
        quiet.record(num_reqs=2, scheduled_drafts=14, admitted_drafts=8, verify_tokens=10)
    assert "prefill_steps" not in caplog.records[-1].getMessage()


def test_av_logger_sampling_predicts_the_emitting_step(av_logger_class):
    # Lane B only copies its device capacities when this says the next recorded
    # step will print, so a wrong answer either loses the field or adds a sync.
    log = av_logger_class(lane="upstream", interval=3)
    seen = []
    for _ in range(7):
        seen.append(log.sampling())
        log.record(num_reqs=1, scheduled_drafts=4, admitted_drafts=4, verify_tokens=5)
    # Step 1 always prints; after that every third step closes a window.
    assert seen == [True, False, False, True, False, False, True]


def test_av_logger_reports_untrimmed_steps_without_dividing_by_zero(av_logger_class, caplog):
    log = av_logger_class(lane="upstream", interval=1)
    with caplog.at_level(logging.WARNING):
        log.record(num_reqs=1, scheduled_drafts=0, admitted_drafts=0, verify_tokens=1)
    message = caplog.records[-1].getMessage()
    assert "kept=100.0%" in message
    assert "trimmed_steps=0/1" in message
    assert "last_caps=n/a" in message


def test_av_logger_names_untrusted_rows_only_when_there_are_any(av_logger_class, caplog):
    log = av_logger_class(lane="upstream", interval=1)
    with caplog.at_level(logging.WARNING):
        log.record(num_reqs=1, scheduled_drafts=4, admitted_drafts=4, verify_tokens=5)
        log.record(num_reqs=1, scheduled_drafts=4, admitted_drafts=4, verify_tokens=5, untrusted_rows=2)
        log.record(
            num_reqs=1,
            scheduled_drafts=4,
            admitted_drafts=4,
            verify_tokens=5,
            untrusted_rows=3,
            out_of_range_rows=1,
        )
    first, second, third = (r.getMessage() for r in caplog.records)
    assert "untrusted_rows" not in first
    assert "untrusted_rows=2" in second and "out_of_range" not in second
    assert "untrusted_rows=3 (out_of_range=1)" in third


def av_config():
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dspark", enable_adaptive_verification=True, num_speculative_tokens=7
        ),
        lora_config=None,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1, enable_dbo=False
        ),
    )


@pytest.fixture
def av_module(monkeypatch, av_logger_class):
    def register(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    class CpuGpuBuffer:
        def __init__(self, *size, dtype, device):
            self.cpu = torch.zeros(size, dtype=dtype, device=device)
            self.gpu = torch.zeros_like(self.cpu)
            self.np = self.cpu.numpy()

        def copy_to_cpu(self):
            self.cpu.copy_(self.gpu)

    envs = register(
        "vllm_ascend.envs",
        VLLM_ASCEND_DSPARK_AV_ADAPT=True,
        VLLM_ASCEND_DSPARK_AV_TP_BROADCAST=False,
        VLLM_ASCEND_DSPARK_EAGER_AV_LOG_INTERVAL=1,
    )
    register("vllm_ascend", envs=envs)
    register("vllm.config", VllmConfig=object)
    register("vllm.config.compilation", CUDAGraphMode=object)
    register("vllm.v1.utils", CpuGpuBuffer=CpuGpuBuffer)
    register("vllm.utils.gpu_sync_debug", gpu_sync_allowed=nullcontext)
    register("vllm.v1.worker.gpu.spec_decode.adaptive_verification", AdaptiveVerificationManager=object)
    group = SimpleNamespace(broadcast=lambda tensor, src: tensor)
    register("vllm.distributed.parallel_state", get_tp_group=lambda: group)
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: SimpleNamespace(record=lambda: None, synchronize=lambda: None))
    load(monkeypatch, f"{PKG}.av_config", "vllm_ascend/worker/v2/spec_decode/dspark/av_config.py")
    return load(
        monkeypatch,
        f"{PKG}.adaptive_verification",
        "vllm_ascend/worker/v2/spec_decode/dspark/adaptive_verification.py",
    )


def test_native_manager_is_preserved_when_wrapper_is_disabled(av_module, monkeypatch):
    config = av_config()
    delegate = object()
    adapt = av_module.adapt_adaptive_verification_manager
    assert adapt(None, config) is None
    monkeypatch.setattr(av_module.envs_ascend, "VLLM_ASCEND_DSPARK_AV_ADAPT", False)
    assert adapt(delegate, config) is delegate
    monkeypatch.setattr(av_module.envs_ascend, "VLLM_ASCEND_DSPARK_AV_ADAPT", True)
    config.speculative_config.enable_adaptive_verification = False
    assert adapt(delegate, config) is delegate
    config.speculative_config.method = "dflash"
    config.speculative_config.enable_adaptive_verification = True
    assert adapt(delegate, config) is delegate


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("speculative_config", "num_speculative_tokens", 16),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("parallel_config", "enable_dbo", True),
    ],
)
def test_unsupported_ascend_adaptation_keeps_native_manager(av_module, section, key, value):
    config = av_config()
    setattr(getattr(config, section), key, value)
    manager = object()
    assert av_module.adapt_adaptive_verification_manager(manager, config) is manager


@pytest.mark.parametrize("broadcast", [False, True])
def test_adaptation_repairs_confidence_and_keeps_native_result(av_module, monkeypatch, caplog, broadcast):
    received = []
    idx_mapping = torch.tensor([0])
    admitted_counts = object()
    result = (torch.tensor([0, 2]), torch.tensor([0, 2]), 1, admitted_counts)
    delegate = SimpleNamespace(
        req_states=SimpleNamespace(device=torch.device("cpu"), max_num_reqs=1),
        num_speculative_steps=3,
        _batch_budget=({"req": 3}, {"req": 1}, 1),
        _batch_draft_capacity=torch.tensor([1], dtype=torch.int32),
        _confidence_probs=torch.empty((1, 3)),
        record_confidences=lambda confidence, batch: received.append((confidence, batch)),
        reallocate_drafts=lambda req_ids, mapping: result,
    )
    monkeypatch.setattr(av_module.envs_ascend, "VLLM_ASCEND_DSPARK_AV_TP_BROADCAST", broadcast)
    monkeypatch.setattr(
        av_module,
        "get_tp_group",
        lambda: SimpleNamespace(broadcast=lambda tensor, src: tensor.mul_(0.5)),
    )
    adaptation = av_module.adapt_adaptive_verification_manager(delegate, av_config())
    confidence = torch.tensor([[float("nan"), 0.4, float("inf")]])
    batch = SimpleNamespace(num_reqs=1)
    with caplog.at_level(logging.WARNING):
        adaptation.record_confidences(confidence, batch)
        adaptation.note_graph_mode("FULL")
        assert adaptation.reallocate_drafts(["req"], idx_mapping) is result
    checked, checked_batch = received.pop()
    torch.testing.assert_close(checked, torch.tensor([[1.0, 0.2 if broadcast else 0.4, 1.0]]))
    assert checked_batch is batch
    assert confidence[0, 1].item() == pytest.approx(0.4)
    assert "graph=FULL=1" in caplog.text


def _engine_env_keys(relative: str) -> tuple[set[str], set[str]]:
    """Environment keys a script's child_env sets, and the ones it clears."""
    import ast

    tree = ast.parse((ROOT / relative).read_text())
    # One script writes these keys as literals and the other through module
    # constants, so resolve the constants or the comparison reports a
    # difference that is only spelling.
    constants: dict[str, str] = {}
    groups: dict[str, list[str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            constants[target.id] = node.value.value
        elif isinstance(node.value, ast.Tuple):
            names = [
                constants[e.id] if isinstance(e, ast.Name) and e.id in constants else e.value
                for e in node.value.elts
                if (isinstance(e, ast.Constant) and isinstance(e.value, str))
                or (isinstance(e, ast.Name) and e.id in constants)
            ]
            if names:
                groups[target.id] = names

    def literals_in(node) -> list[str]:
        """String keys in a loop's iterable, whether written out or named."""
        if isinstance(node, ast.Name):
            return groups.get(node.id, [])
        if isinstance(node, (ast.Tuple, ast.List)):
            out = []
            for element in node.elts:
                key = None
                if isinstance(element, ast.Constant) and isinstance(element.value, str):
                    key = element.value
                elif isinstance(element, ast.Name):
                    key = constants.get(element.id)
                if key is not None:
                    out.append(key)
            return out
        return []

    def key_of(node) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        return None

    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "child_env")
    keys: set[str] = set()
    cleared: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and getattr(target.value, "id", None) == "env":
                    key = key_of(target.slice)
                    if key is not None:
                        keys.add(key)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setdefault"
            and getattr(node.func.value, "id", None) == "env"
            and node.args
        ):
            key = key_of(node.args[0])
            if key is not None:
                keys.add(key)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "pop"
            and getattr(node.func.value, "id", None) == "env"
            and node.args
        ):
            # A key a script deliberately clears is a lane knob, not engine
            # setup -- the benchmark clears exactly the ones the gate sets per
            # lane, so this is what separates the two kinds.
            key = key_of(node.args[0])
            if key is not None:
                cleared.add(key)
        elif isinstance(node, ast.For) and any(
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "pop"
            and getattr(inner.func.value, "id", None) == "env"
            for inner in ast.walk(node)
        ):
            # `for key in (...): env.pop(key, None)` -- the keys are on the
            # iterable, not on the call.
            cleared.update(literals_in(node.iter))
    return keys, cleared


def test_both_scripts_build_the_same_engine():
    """The gate and the benchmark must not drift apart in engine setup.

    They construct engines independently, so an alignment made in one silently
    does not apply to the other. That happened with the compile cache: the
    benchmark disabled it after a stale artifact crashed a run, the gate did
    not, and the same crash arrived there days later. Comparing the literal
    keys means the next addition has to be made in both or fail here.
    """
    gate_set, _ = _engine_env_keys("examples/dspark_adaptive_verify.py")
    benchmark_set, lane_knobs = _engine_env_keys("examples/dspark_adaptive_verify_throughput.py")
    gate = gate_set - lane_knobs
    benchmark = benchmark_set - lane_knobs
    assert gate, "no engine env found in the gate script"
    assert lane_knobs, "no lane knobs found, so the two kinds cannot be told apart"
    assert gate == benchmark, (
        f"only in the gate: {sorted(gate - benchmark)}; only in the benchmark: {sorted(benchmark - gate)}"
    )
    # The one that caused it, named so a future removal is deliberate.
    assert "VLLM_DISABLE_COMPILE_CACHE" in gate


def test_full_graph_gate_uses_config_driven_av_and_clears_overrides(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DSPARK_AV_ADAPT", "0")
    gate = load(monkeypatch, "dspark_gate", "examples/dspark_adaptive_verify.py")
    for lane in ("baseline", "upstream"):
        assert "VLLM_ASCEND_DSPARK_AV_ADAPT" not in gate.child_env(lane, 4096)
    with pytest.raises(ValueError, match="unknown lane"):
        gate.child_env("threshold:0.4", 4096)
