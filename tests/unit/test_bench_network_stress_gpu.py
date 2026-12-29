"""CPU tests for the GPU pass of the network stress cases: the helpers that need no GPU."""

from __future__ import annotations

import numpy as np

from inundation.bench import network_stress as ns
from inundation.bench import network_stress_gpu as gpu
from inundation.network import initial_state


def test_first_over_names_the_first_time_and_node_above_the_limit() -> None:
    times = np.array([0.0, 1.0, 2.0])
    depth = np.array([[0.1, 0.2], [0.3, 0.9], [2.0, 0.1]])
    got = gpu.first_over(times, depth, np.array([0.5, 0.5, 0.5]))
    assert got == {"t_s": 1.0, "node": 1, "depth_m": 0.9, "depth_before_m": 0.2}
    assert gpu.first_over(times, depth, np.full(3, 5.0)) is None


def test_reference_steps_land_on_every_time_and_keep_the_peak() -> None:
    table = ns.kerger_table(ns.KERGER, 5.0)
    lateral = np.zeros(table.n_nodes)
    lateral[0] = 0.01
    times = np.array([0.0, 0.25, 0.5])
    depth0 = np.full(table.n_nodes, 0.2)
    depth, flow, peak, steps, state = gpu.reference_steps(
        table, initial_state(table, depth0), lambda _t: lateral, times, 0.1
    )
    assert depth.shape == (3, table.n_nodes)
    assert flow.shape == (3, table.n_conduits)
    assert steps >= 6
    assert np.all(peak >= depth.max(axis=0) - 1e-15)
    np.testing.assert_array_equal(depth[-1], state.depth)
    assert depth[-1, 0] > 0.2


def test_compare_scales_by_the_reference() -> None:
    ref = np.array([[1.0, 2.0]])
    got = gpu.compare(ref + 0.1, ref, ref * 2.0, ref)
    assert np.isclose(got["depth_max_abs_m"], 0.1)
    assert np.isclose(got["depth_worst_rel"], 0.05)
    assert np.isclose(got["flow_worst_rel"], 1.0)
