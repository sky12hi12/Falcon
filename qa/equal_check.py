from amplify import sum
from Falcon2 import ImportInputJSON, AnnealingInfo, Prepare

edges, group = ImportInputJSON("ChengRW1000")
parameters = AnnealingInfo(edges, group)

x, new_qubo, _, _ = Prepare(edges, group, parameters)

old_qubo = parameters.feed_dict["w_selectEdge"] * sum(
    (
        sum(
            group[c][e] * x[e]
            for e in range(parameters.num_edges)
        ) - 1
    ) ** 2
    for c in range(parameters.num_const)
)

print(old_qubo)
print(new_qubo)
print(old_qubo == new_qubo)