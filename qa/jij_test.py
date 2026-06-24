import itertools
import time

import jijmodeling as jm
import numpy as np


def build_falcon2_problem():
    """Build Falcon2.Prepare's QUBO expression with JijModeling."""
    problem = jm.Problem("Falcon2 Prepare", sense=jm.ProblemSense.MINIMIZE)

    num_const = problem.Length("num_const")
    num_edges = problem.Length("num_edges")
    group = problem.Binary("Group", shape=(num_const, num_edges))
    w_select_edge = problem.Float("w_selectEdge")
    x = problem.BinaryVar("x", shape=(num_edges,))

    one_group_penalty = lambda c: (
        jm.sum(num_edges, lambda e: group[c, e] * x[e]) - 1
    ) ** 2
    problem += w_select_edge * jm.sum(
        num_const,
        lambda c: one_group_penalty(c),
    )

    return problem, x


def make_instance_data(edges, Group, parameters):
    group_array = np.asarray(Group, dtype=np.int64)
    if group_array.ndim != 2:
        raise ValueError("Group must be a 2D matrix: Group[constraint][edge].")
    if len(edges) != group_array.shape[1]:
        raise ValueError(
            f"#edges mismatch: len(edges)={len(edges)}, "
            f"Group columns={group_array.shape[1]}"
        )

    return {
        "num_const": group_array.shape[0],
        "num_edges": group_array.shape[1],
        "Group": group_array,
        "w_selectEdge": parameters.feed_dict["w_selectEdge"],
    }


def PrepareJij(edges, Group, parameters):
    prepare_start = time.time()

    build_start = time.time()
    problem, x = build_falcon2_problem()
    instance_data = make_instance_data(edges, Group, parameters)
    build_end = time.time()
    print(f"JijModeling problem build time: {(build_end - build_start) * 1000:.4f} ms")

    compile_start = time.time()
    instance = problem.eval(instance_data, constraint_detection=False)
    compile_end = time.time()
    print(f"OMMX instance compile time: {(compile_end - compile_start) * 1000:.4f} ms")

    prepare_time = (time.time() - prepare_start) * 1000
    return [x, problem, instance, instance_data, prepare_time]


def falcon2_penalty(Group, x_solution, w_selectEdge=1):
    return w_selectEdge * sum(
        (sum(included * selected for included, selected in zip(group, x_solution)) - 1)
        ** 2
        for group in Group
    )


def verify_against_direct_formula(edges, Group, parameters):
    PrepareJij(edges, Group, parameters)

    values = []
    for x_solution in itertools.product([0, 1], repeat=len(edges)):
        values.append(
            (
                x_solution,
                falcon2_penalty(
                    Group,
                    x_solution,
                    parameters.feed_dict["w_selectEdge"],
                ),
            )
        )

    print("Direct Falcon2 penalty values:")
    for x_solution, energy in values:
        print(f"x={x_solution}: {energy}")

    return values


class AnnealingInfo:
    def __init__(self, edges, Group):
        self.num_reads = 1000
        self.annealing_time = 20
        self.num_const = len(Group)
        self.num_edges = len(edges)
        self.feed_dict = {"w_selectEdge": 1}
        self.printDetails = False


if __name__ == "__main__":
    sample_edges = [0, 1, 2]
    sample_group = [
        [1, 0, 1],
        [0, 1, 1],
    ]
    sample_parameters = AnnealingInfo(sample_edges, sample_group)

    verify_against_direct_formula(sample_edges, sample_group, sample_parameters)
