# verification,preparationの並列化
import json
import time
import math
import builtins
import numpy as np
import jijmodeling as jm
import statistics as stats
from concurrent.futures import ThreadPoolExecutor
from amplify import FixstarsClient, solve, VariableGenerator, Model, Values, sum, DWaveSamplerClient
from datetime import timedelta

def ImportInputJSON(fileName):
    print('json/' + fileName + '/columns.json')
    with open('json/' + fileName + '/columns.json') as f:
        columns = json.load(f)

    with open('json/' + fileName + '/Table.json') as f:
        Table = json.load(f)
    
    #print("edges") 総実行時間を短くするために一旦コメントアウト
    #print(columns)
    #print()

    #print("Group")　総実行時間を短くするために一旦コメントアウト
    #print(Table)
    #print()

    return columns, Table

#各種アニーリングパラメータを設定するクラス
class AnnealingInfo:

    #コンストラクタ 全ての必要なパラメータ値を入手する
    def __init__(self, edges, Group):
        self.num_reads = 1000
        self.annealing_time = 20

        self.num_const = len(Group)
        self.num_edges = len(edges)

        self.feed_dict = {"w_selectEdge" : 1}
        self.printDetails = False

        print("success for build constractor")

    def Print(self):
        print()
        print(f"#constraints = {self.num_const}, #edges = {self.num_edges}")
        print()

        print(f"annealing_time : {self.annealing_time}")
        print(f"num_reads : {self.num_reads}")
        print()

        print(f"w_selectEdge = {self.feed_dict['w_selectEdge']}")
        print()

        #print(self.num_reads*self.annealing_time)
    
    #アニーリングのパラメータを変更したい時の関数
    def ChangeParameters(self, num_reads=1000, annealing_time=20, w_selectEdge=1, printDetails=False):
        self.num_reads = num_reads
        self.annealing_time = annealing_time
        self.feed_dict['w_selectEdge'] = w_selectEdge
        self.printDetails = printDetails

def TimeToSolution(tau, feasibleRate, targetProbability):
    if feasibleRate <= 0:
        time = math.inf
    elif feasibleRate >= 1:
        time = tau
    else:
        time = tau * math.ceil(math.log(1-targetProbability)/math.log(1-feasibleRate))
    return time

def BuildFalcon2JijProblem():
    problem = jm.Problem("Falcon2 Prepare", sense=jm.ProblemSense.MINIMIZE)

    num_const = problem.Length("num_const")
    num_edges = problem.Length("num_edges")
    group = problem.Binary("Group", shape=(num_const, num_edges))
    w_select_edge = problem.Float("w_selectEdge")
    x = problem.BinaryVar("x", shape=(num_edges,))

    problem += w_select_edge * jm.sum(
        num_const,
        lambda c: (
            jm.sum(num_edges, lambda e: group[c, e] * x[e]) - 1
        ) ** 2,
    )

    return problem, x

def MakeJijInstanceData(edges, Group, parameters):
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

def Prepare(edges, Group, parameters):
    prepare_start = time.time()

    jij_build_start = time.time()
    jij_problem, jij_x = BuildFalcon2JijProblem()
    jij_instance_data = MakeJijInstanceData(edges, Group, parameters)
    jij_build_end = time.time()
    print(f"JijModeling problem build time: {(jij_build_end - jij_build_start)*1000:.4f} ms")

    jij_compile_start = time.time()
    jij_instance = jij_problem.eval(jij_instance_data, constraint_detection=False)
    jij_compile_end = time.time()
    print(f"OMMX instance compile time: {(jij_compile_end - jij_compile_start)*1000:.4f} ms")

    # Amplify solve() does not accept the OMMX instance directly in this SDK,
    # so keep the existing Amplify model as the executable representation.
    gen = VariableGenerator()
    x = gen.array("Binary", parameters.num_edges)

    sparse_groups = [
        [e for e, included in enumerate(group) if included]
        for group in Group
    ]

    amplify_build_start = time.time()
    qubo = parameters.feed_dict["w_selectEdge"] * sum(
        (sum(x[e] for e in edge_indices) - 1) ** 2
        for edge_indices in sparse_groups
    )
    amplify_build_end = time.time()
    print(f"Amplify QUBO build time: {(amplify_build_end - amplify_build_start)*1000:.4f} ms")

    model_start = time.time()
    model = Model(qubo)
    model_end = time.time()
    print(f"Amplify model build time: {(model_end - model_start)*1000:.4f} ms")

    prepare_end = time.time()
    prepare_time = (prepare_end - prepare_start) * 1000 #msで取得
    QUBO = [
        x,
        qubo,
        model,
        prepare_time,
        jij_problem,
        jij_instance,
        jij_instance_data,
        jij_x,
    ]
    return QUBO

def ExecuteIsing(edges, Group, parameters, QUBO):
    #QAにかける
    # Amplifyを使う
    client = FixstarsClient()
    client.token = "AE/s4aE0el06AAGWbxbdMTGUOhLeBHqH5E8"  # Amplify AE
    client.parameters.timeout = timedelta(milliseconds= 100)  # 無料プランでは10秒まで、Qobraのannealing_timeに対応する
    #parameters.num_reads * parameters.annealing_time
    print(client.version)
    #client.parameters.outputs.num_outputs = 0  # 発見した全ての解を返す

    model = QUBO[2]
    result = solve(model, client, num_solves=parameters.num_reads)
    if len(result.solutions) == 0:
        raise RuntimeError("At least one of the constraints is not satisfied.")
    #print(result.client_result.execution_time)
    execution_time = result.execution_time.total_seconds() * 1000 #実行時間をmsで取得
    response_time = result.response_time.total_seconds() * 1000
    total_time = result.total_time.total_seconds() * 1000

    print()
    #print(result.solutions)
    #print('[executon_time]')
    #print(f"execution_time:{execution_time}")
    #print(f"total_time:{total_time}")
    print(f"number of obtained solutions:{len(result.solutions)}")
    print()
    info = [execution_time, response_time, total_time, len(result.solutions)]
    return result, info

def ExecuteQA(edges, Group, parameters, QUBO):
    #QAにかける
    # Amplifyを使う
    #client = FixstarsClient()
    client = DWaveSamplerClient()
    client.token = "DWAVE/n3Xnj1dtQRaksF34XtMmGjsHB40mF9qx"  # D-wave
    client.solver = "Advantage_system4" #Advantage_system4.1→論文と同じsolver, Advantage_system6.4も使える→実行時間が結構早くなる
    #print(client.properties["parameters"])
    #client.parameters.timeout = timedelta(milliseconds= 1)  # 無料プランでは10秒まで、Qobraのannealing_timeに対応する
    client.parameters.annealing_time = parameters.annealing_time
    client.parameters.num_reads = parameters.num_reads
    #parameters.num_reads * parameters.annealing_time
    #print(client.version)
    #client.parameters.outputs.num_outputs = 0  # 発見した全ての解を返す

    model = QUBO[1]
    result = solve(model, client)
    if len(result.solutions) == 0:
        raise RuntimeError("At least one of the constraints is not satisfied.")
    response_time = result.response_time.total_seconds() * 1000
    total_time = result.total_time.total_seconds() * 1000
    print()
    #print(result.solutions)
    #print('[executon_time]')
    #print(f"execution_time:{execution_time}")
    print(f"number of obtained solutions:{len(result.solutions)}")
    #print(f"result:info{result.client_result.info}")
    #print(f"total_time:{total_time}")
    print()
    result_info = result.client_result.info
    execution_time = result_info['timing']['qpu_sampling_time'] / 1000 #ms
    info = [execution_time, response_time, total_time, len(result.solutions)]

    return result, info

def Execute(edges, Group, parameters, QUBO):
    threshold = 1500
    if parameters.num_edges >= threshold:
        print("#edges is big, so solve with Ising machine.")
        result = ExecuteIsing(edges, Group, parameters, QUBO)
    else:
        print("#edges is small, so solve with QA.")
        result = ExecuteQA(edges, Group, parameters, QUBO)

    return result  

def Solve(edges, Group, parameters, QUBO):
    result, info = Execute(edges, Group, parameters, QUBO)
    prepare_time = QUBO[3]
    #実行結果を得る
    solution_energies = []
    feasible_solutions_count = 0
    sol_violation_count = 0


    #並列化したい
    verify_start = time.time()
    x = QUBO[0]
    qubo = QUBO[1]
    #ここから下を変更する
    verification_workers = 16
    constraint_chunk_size = max(1, math.ceil(parameters.num_const / verification_workers))
    constraint_ranges = [
        range(start, min(start + constraint_chunk_size, parameters.num_const))
        for start in range(0, parameters.num_const, constraint_chunk_size)
    ]

    def verify_solution(sol, executor):
        values = sol.values  # これが解の値を持つ amplify.Values オブジェクト
        #print(values)
        energy = qubo.evaluate(values)
        #solution_time = sol.time.total_seconds() * 1000
        #print(solution_time)

        # 変数 'x' の値を取り出す方法は以下のように
        x_solution = [values[x[e]] for e in range(parameters.num_edges)]

        def count_violations(c_range):
            violations_count = 0
            for c in c_range:
                constraint_sum = 0
                for e in range(parameters.num_edges):
                    constraint_sum += Group[c][e] * x_solution[e]
                violation_amount = (constraint_sum - 1)**2
                if violation_amount > 0: 
                    violations_count += 1
            return violations_count

        current_solution_violations_count = builtins.sum(executor.map(count_violations, constraint_ranges))
        return energy, current_solution_violations_count != 0

    with ThreadPoolExecutor(max_workers=verification_workers) as executor:
        for sol in result.solutions:
            energy, has_violation = verify_solution(sol, executor)
            solution_energies.append(energy)
            if has_violation:
                sol_violation_count +=1
    verify_end = time.time()
    verification_time = verify_end - verify_start

    # 統計情報など
    minimum_cost = min(solution_energies)
    count = solution_energies.count(minimum_cost)
    feasibleSolutionRate = 1- sol_violation_count / parameters.num_reads

    # TTS に使う平均1回時間
    oneExecTime = info[0] / parameters.num_reads  # 単位:ミリ秒

    resultTable = {
        'min': min(solution_energies),
        'mean': stats.mean(solution_energies),
        'max': max(solution_energies),
        'feasibleRate': feasibleSolutionRate,
        'time': oneExecTime,
        'TTS': TimeToSolution(oneExecTime, feasibleSolutionRate, 0.99)
    }

    if parameters.printDetails==True:
        print()
        print('[Execution Result]')
        print('Feasible Solution Rate:',feasibleSolutionRate)
        print('Each Violation Count:', len(result.solutions) - feasible_solutions_count)
        print('Minimum Cost:', resultTable['min'])
        print('Minimum Cost Result Count:', count)
        print()
        print('[Execution Time (ms)]')
        print('prepare_time: ', prepare_time)
        print('sampling_time: ', info[2])
        print('execution_time/a execution: ', resultTable['time'])
        print('Time to Solution (TTS): ', resultTable['TTS'])
        print('verification time(s):', verification_time)
        #print('total_time: ', prepare_time * 1000+response.info['sampling_time'] / 1000+response.info['execution_time'] / 1000)
        print()
        print('[Energy statistics]')
        print('最小値:', resultTable['min'])
        print('最大値:', resultTable['max'])
        """
        print('平均値:', stats.mean(solution_energies))
        print('中央値:', stats.median(solution_energies))
        print('分散:', stats.variance(solution_energies))
        print('標準偏差:', stats.stdev(solution_energies))
        print('25%tile:', np.percentile(np.array(solution_energies), 25))
        print('75%tile:', np.percentile(np.array(solution_energies), 75))
        """
    
    return resultTable   
  
def Main(fileName):
    start = time.time()
    edges, Group = ImportInputJSON(fileName)

    #AnnealingInfoのインスタンス作成
    parameters = AnnealingInfo(edges, Group)
    parameters.ChangeParameters(num_reads=1, annealing_time=10, printDetails=True)
    parameters.Print()
    QUBO = Prepare(edges, Group, parameters)
    Solve(edges, Group, parameters, QUBO)
    end = time.time()
    print(f"Total execution time: {(end - start):.4f} seconds")


if __name__ == "__main__":
    Main('chengRW1000')
