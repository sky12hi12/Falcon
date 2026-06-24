#ゴリ押し実装
import json
import time
import math
import numpy as np
import statistics as stats
from amplify import FixstarsClient, solve, VariableGenerator, Model, Values, sum, DWaveSamplerClient
from datetime import timedelta

def ImportInputJSON(fileName):
    print('json/' + fileName + '/columns.json')
    with open('json/' + fileName + '/columns.json') as f:
        columns = json.load(f)

    with open('json/' + fileName + '/Table.json') as f:
        Table = json.load(f)
    
    print("edges")
    print(columns)
    print()

    print("Group")
    print(Table)
    print()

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
    if feasibleRate==1:
        time = tau
    else:
        time = tau * math.ceil(math.log(1-targetProbability)/math.log(1-feasibleRate))
    return time

def ExecuteIsing(edges, Group, parameters):
    #QUBO式を作っていく
    gen = VariableGenerator()
    x = gen.array("Binary", parameters.num_edges) #変数のタイプと数を指定

    #目的関数、制約関数の設定
    def buildQuboConstraint(x):
        constraints = [
        (sum(Group[c][e] * x[e] for e in range(parameters.num_edges)) - 1) ** 2
        for c in range(parameters.num_const)
        ]
        H = parameters.feed_dict["w_selectEdge"] * sum(constraints) #制約条件に重みをつける
        return H

    
    #ここから時間計測開始
    anneal_start = time.time()
    prepare_start = time.time()

    #モデルにコンパイルする
    qubo = buildQuboConstraint(x)
    model = Model(qubo)
    #print(model)

    prepare_end = time.time()
    prepare_time = (prepare_end - prepare_start) * 1000 #msで取得

    #QAにかける
    # Amplifyを使う
    client = FixstarsClient()
    client.token = "AE/vcMOPV7ksqD8nRxe7enLTzBhZZeoRBt0"  # Amplify AE
    client.parameters.timeout = timedelta(milliseconds= 100)  # 無料プランでは10秒まで、Qobraのannealing_timeに対応する
    #タイムアウトを変えてみて、性能を測ってみる
    #feasible rateが変化する境目を探してみる
    #parameters.num_reads * parameters.annealing_time
    print(client.version)
    #client.parameters.outputs.num_outputs = 0  # 発見した全ての解を返す

    result = solve(model, client, num_solves=parameters.num_reads)
    if len(result.solutions) == 0:
        raise RuntimeError("At least one of the constraints is not satisfied.")
    execution_time = result.execution_time.total_seconds() * 1000 #実行時間をmsで取得
    response_time = result.response_time.total_seconds() * 1000
    total_time = result.total_time.total_seconds() * 1000
    print()
    #print(result.solutions)
    print('[executon_time]')
    print(f"execution_time:{execution_time}")
    #print(f"total_time:{total_time}")
    print()

    #実行結果を得る
    solution_energies = []
    feasible_solutions_count = 0

    verify_start = time.time()
    #ここから下を変更する
    for sol in result.solutions:
        values = sol.values  # これが解の値を持つ amplify.Values オブジェクト
        #print(values)
        energy = qubo.evaluate(values)
        solution_energies.append(energy)
        #solution_time = sol.time.total_seconds() * 1000
        #print(solution_time)

        # 変数 'x' の値を取り出す方法は以下のように
        x_solution = {e: values[x[e]] for e in range(parameters.num_edges)}

        current_solution_violations_count = 0
        for c in range(parameters.num_const):
            constraint_sum = 0
            for e in range(parameters.num_edges):
                x_val = values[x[e]]
                constraint_sum += Group[c][e] * x_val
            violation_amount = (constraint_sum - 1)**2
            if violation_amount > 0: 
                current_solution_violations_count += 1
        
        if current_solution_violations_count == 0:
            feasible_solutions_count += 1
    verify_end = time.time()
    verification_time = verify_end - verify_start

    # 統計情報など
    minimum_cost = min(solution_energies)
    count = solution_energies.count(minimum_cost)
    feasibleSolutionRate = feasible_solutions_count / len(result.solutions)

    # TTS に使う平均1回時間
    oneExecTime = execution_time / len(result.solutions)  # 単位:ミリ秒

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
        print('sampling_time: ', total_time)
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

def ExecuteQA(edges, Group, parameters):
    #QUBO式を作っていく
    gen = VariableGenerator()
    x = gen.array("Binary", parameters.num_edges) #変数のタイプと数を指定

    #目的関数、制約関数の設定
    def buildQuboConstraint(x):
        constraints = [
        (sum(Group[c][e] * x[e] for e in range(parameters.num_edges)) - 1) ** 2
        for c in range(parameters.num_const)
        ]
        H = parameters.feed_dict["w_selectEdge"] * sum(constraints) #制約条件に重みをつける
        return H

    
    #ここから時間計測開始
    anneal_start = time.time()
    prepare_start = time.time()

    #モデルにコンパイルする
    qubo = buildQuboConstraint(x)
    model = Model(qubo)
    #print(model)

    prepare_end = time.time()
    prepare_time = (prepare_end - prepare_start) * 1000 #msで取得

    #QAにかける
    # Amplifyを使う
    #client = FixstarsClient()
    client = DWaveSamplerClient()
    client.token = "DWAVE/z2TSoJGeVuY2ydPVjwfUynb2XmuXNvB5"  # D-wave
    client.solver = "Advantage_system4.1" #Advantage_system4.1→論文と同じsolver, Advantage_system6.4も使える→実行時間が結構早くなる
    #print(client.properties["parameters"])
    #client.parameters.timeout = timedelta(milliseconds= 1)  # 無料プランでは10秒まで、Qobraのannealing_timeに対応する
    client.parameters.annealing_time = parameters.annealing_time
    client.parameters.num_reads = parameters.num_reads
    #タイムアウトを変えてみて、性能を測ってみる
    #feasible rateが変化する境目を探してみる
    #parameters.num_reads * parameters.annealing_time
    print(client.version)
    #client.parameters.outputs.num_outputs = 0  # 発見した全ての解を返す

    result = solve(model, client)
    if len(result.solutions) == 0:
        raise RuntimeError("At least one of the constraints is not satisfied.")
    execution_time = result.execution_time.total_seconds() * 1000 #実行時間をmsで取得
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

    #実行結果を得る
    solution_energies = []
    feasible_solutions_count = 0
    sol_violation_count = 0
    result_info = result.client_result.info
    #print(result_info)
    qpu_sampling_time = result_info['timing']['qpu_sampling_time']

    verify_start = time.time()
    #ここから下を変更する
    for sol in result.solutions:
        values = sol.values  # これが解の値を持つ amplify.Values オブジェクト
        #print(values)
        energy = qubo.evaluate(values)
        solution_energies.append(energy)
        #solution_time = sol.time.total_seconds() * 1000
        #print(solution_time)

        # 変数 'x' の値を取り出す方法は以下のように
        x_solution = {e: values[x[e]] for e in range(parameters.num_edges)}

        #得られたそれぞれの解に対して、違反を検知する
        current_solution_violations_count = 0
        for c in range(parameters.num_const):
            constraint_sum = 0
            for e in range(parameters.num_edges):
                x_val = values[x[e]]
                constraint_sum += Group[c][e] * x_val
            violation_amount = (constraint_sum - 1)**2
            if violation_amount > 0: # わずかな数値誤差を許容
                current_solution_violations_count += 1
        
        if current_solution_violations_count != 0:
            sol_violation_count += 1
    verify_end = time.time()
    verification_time = verify_end - verify_start

    # 統計情報など
    minimum_cost = min(solution_energies)
    count = solution_energies.count(minimum_cost)
    #feasibleSolutionRate = feasible_solutions_count / len(result.solutions)
    #feasibleSolutionRate = feasible_solutions_count / parameters.num_reads
    feasibleSolutionRate = 1- sol_violation_count / parameters.num_reads

    # TTS に使う平均1回時間
    oneExecTime = qpu_sampling_time / parameters.num_reads / 1000  # 単位:ミリ秒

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
        print('Violation Count:', sol_violation_count)
        print('Minimum Cost:', resultTable['min'])
        print('Minimum Cost Result Count:', count)
        print()
        print('[Execution Time (ms)]')
        print('prepare_time: ', prepare_time)
        print('sampling_time: ', total_time)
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
    
def Solve(edges, Group, parameters):
    if parameters.num_edges >= 2000:
        print("#edges is big, so solve with Ising machine.")
        ExecuteIsing(edges, Group, parameters)
    else:
        print("#edges is small, so solve with QA.")
        ExecuteQA(edges, Group, parameters)

def Main(fileName):
    edges, Group = ImportInputJSON(fileName)

    #AnnealingInfoのインスタンス作成
    parameters = AnnealingInfo(edges, Group)
    parameters.ChangeParameters(num_reads=1000, annealing_time=100, printDetails=True)
    parameters.Print()

    Solve(edges, Group, parameters)


if __name__ == "__main__":
    Main('chengRW2000')