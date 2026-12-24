#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CPU checks of the SCR planning helpers (no GPU, no SGLang needed).

    python tests/unit_test.py
"""
import os
import sys
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

os.environ["KVREUSE_ENABLED"] = "0"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from suffix_cache_reuse import overlay as o  # noqa: E402


class Req:
    pass


def test_find_session_respects_cache_key():
    ids = list(range(3000))
    sessions = {
        "a": {"sid": "a", "key": "tenant-a", "token_ids": ids, "side_slot": 0},
        "b": {"sid": "b", "key": None, "token_ids": ids, "side_slot": 1},
    }
    new = ids[:2000] + list(range(5000, 5100)) + ids[2100:]
    assert o._find_session(sessions, new, "tenant-a") == "a"
    assert o._find_session(sessions, new, None) == "b"
    assert o._find_session(sessions, new, "tenant-c") is None


def test_fallback_keeps_own_state_before_first_splice():
    r = Req()
    r._kvreuse_ssm_shadow = None
    o._v6_fallback_ssm(r, {"radix_a": True, "bi": 1, "ssm_restore": True, "side_slot": 3})
    assert r._kvreuse_ssm_shadow is None


def test_fallback_restores_after_materialised_lead():
    r = Req()
    r._kvreuse_ssm_shadow = None
    o._v6_fallback_ssm(r, {"ssm_restore": True, "side_slot": 3})
    assert r._kvreuse_ssm_shadow == 3


def test_fallback_without_restore_leaves_state():
    r = Req()
    r._kvreuse_ssm_shadow = None
    o._v6_fallback_ssm(r, {"radix_a": True, "bi": 2, "ssm_restore": False, "side_slot": 3})
    assert r._kvreuse_ssm_shadow is None


def test_recompute_from():
    ids = [1, 7, 2, 3, 7, 4, 5, 7, 6]
    with patch.dict(o._RT, {"turn_id": 7}):
        assert o._recompute_from("tail", ids, [2, 5]) == len(ids)
        assert o._recompute_from("turn", ids, [2, 5]) == 4
        assert o._recompute_from("suffix", ids, [2, 5]) == 5
        assert o._recompute_from("turn", [1, 2], []) == 2
    with patch.dict(o._RT, {"turn_id": None}):
        assert o._recompute_from("turn", ids, [2]) == len(ids)


def test_diff_opcodes_short_fallback_without_sglang():
    with patch.multiple(o, _FASTDIFF=True, _FASTDIFF_MIN=2048):
        with patch.object(o, "_fast_opcodes") as fast:
            assert o._diff_opcodes([1, 2, 3], [1, 9, 3]) == [
                ("equal", 0, 1, 0, 1),
                ("replace", 1, 2, 1, 2),
                ("equal", 2, 3, 2, 3),
            ]
            fast.assert_not_called()


def test_diff_opcodes_fast_path_without_sglang():
    old = list(range(4096))
    new = old[:2048] + [9999] + old[2049:]
    with patch.multiple(o, _FASTDIFF=True, _FASTDIFF_MIN=2048, _STATS={}):
        with patch.object(o, "_fast_opcodes", wraps=o._fast_opcodes) as fast:
            ops = o._diff_opcodes(old, new)
            fast.assert_called_once_with(old, new)
            assert o._verify_ops(old, new, ops)
            assert any(tag != "equal" for tag, *_ in ops)
            assert o._STATS == {"fastdiff_ok": 1}


def test_diff_opcodes_rejected_fast_plan_falls_back_without_sglang():
    old, new = [1, 2, 3], [1, 9, 3]
    # A false equality is rejected by the existing verifier.
    invalid = [("equal", 0, 3, 0, 3)]
    with patch.multiple(o, _FASTDIFF=True, _FASTDIFF_MIN=0, _STATS={}):
        with patch.object(o, "_fast_opcodes", return_value=invalid) as fast:
            with patch.object(o, "_log") as log:
                assert o._diff_opcodes(old, new) == [
                    ("equal", 0, 1, 0, 1),
                    ("replace", 1, 2, 1, 2),
                    ("equal", 2, 3, 2, 3),
                ]
                fast.assert_called_once_with(old, new)
                log.assert_called_once()
                assert o._STATS == {"fastdiff_reject": 1}


def _plan_edit(old, new):
    sess = {
        "sid": "s", "key": None, "token_ids": old[:],
        "positions": list(range(len(old))), "side_slot": 0,
        "n_side": len(old), "side_ids": old[:],
    }
    scheduler = SimpleNamespace(
        _kvreuse_sessions=OrderedDict(s=sess),
        tp_worker=SimpleNamespace(model_runner=None),
    )
    req = SimpleNamespace(origin_input_ids=new, extra_key=None)
    with patch.multiple(
        o, _RT={"alloc": object()}, _STATS=o._STATS.copy(),
        _TRACE=False, _DEBUG=False, _V6=True, _PIN_ONLY=False,
        _V6_MIN_TAIL=64, _V6_MIN_EXTEND=16, _MAX_BLOCKS=1,
        _FASTDIFF=True, _FASTDIFF_MIN=2048, _CDC_TARGET=64, _CDC_EXTEND=True,
    ):
        o._kvreuse_intercept(scheduler, req)
        assert req._kvreuse_session is sess
        assert sess["token_ids"] == new
        assert sess["positions"] == list(range(len(new)))
        return getattr(req, "_kvreuse_plan", None), o._STATS["passthrough_turns"]


def _assert_tail(plan, passthrough, old, new, row0, bprime_end, n_c):
    assert plan is not None
    assert passthrough == 0
    tail = plan["tail"]
    assert tail is not None
    assert tail["bprime_end"] == bprime_end
    assert tail["rows"] == list(range(row0, row0 + n_c - 16))
    assert [old[i] for i in tail["rows"]] == new[bprime_end:bprime_end + n_c - 16]
    assert tail["n_c"] == n_c
    assert tail["kext"] == 16


def test_plan_middle_deletion_reuses_shifted_suffix():
    for n_a, n_c in ((1024, 128), (2048, 256)):
        a, c = list(range(n_a)), list(range(5000, 5000 + n_c))
        old, new = a + [9000] + c, a + c
        plan, passthrough = _plan_edit(old, new)
        _assert_tail(plan, passthrough, old, new, n_a + 1, n_a, n_c)
        assert plan["tail"]["lead_new_end"] == n_a
        assert plan["tail"]["old_pos"] == plan["tail"]["rows"]


def test_plan_middle_insertion_reuses_shifted_suffix():
    for n_a, n_c in ((1024, 128), (2048, 256)):
        a, c = list(range(n_a)), list(range(5000, 5000 + n_c))
        old, new = a + c, a + [9000] + c
        plan, passthrough = _plan_edit(old, new)
        _assert_tail(plan, passthrough, old, new, n_a, n_a + 1, n_c)
        assert plan["tail"]["lead_new_end"] == n_a
        assert plan["tail"]["old_pos"] == plan["tail"]["rows"]


def test_plan_middle_insertion_with_appended_turn_reuses_shifted_suffix():
    for n_a, n_c in ((1024, 128), (2048, 256)):
        a, c = list(range(n_a)), list(range(5000, 5000 + n_c))
        old, new = a + c, a + [9000] + c + list(range(7000, 7040))
        plan, passthrough = _plan_edit(old, new)
        _assert_tail(plan, passthrough, old, new, n_a, n_a + 1, n_c)


def test_plan_unchanged_append_and_truncate_still_pass_through():
    for n in (1152, 2304):
        old = list(range(n))
        for new in (old[:], old + [9000], old[:-1]):
            plan, passthrough = _plan_edit(old, new)
            assert plan is None
            assert passthrough == 1


def test_plan_same_length_replacement_still_reuses_suffix():
    a, c = list(range(1024)), list(range(5000, 5128))
    old, new = a + [9000] + c, a + [9001] + c
    plan, passthrough = _plan_edit(old, new)
    _assert_tail(plan, passthrough, old, new, 1025, 1025, 128)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"unit: {len(tests)} passed")
