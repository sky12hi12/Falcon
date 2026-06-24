import json
import time
import math
import numpy as np
import statistics as stats
from amplify import FixstarsClient, solve, VariableGenerator, Model, Values
from datetime import timedelta

def ImportImputJSON(fileName):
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
    
    #アニーリングのパラメータを変更したい時の関数
    def ChangeParameters(self, num_reads=1000, annealing_time=20, w_selectEdge=1, printDetails=False):
        self.num_reads = num_reads
        self.feed_dict['w_selectEdge'] = w_selectEdge
        self.annealing_time = annealing_time
        self.printDetails = printDetails

def TimeToSolution(tau, feasibleRate, targetProbability):
    if feasibleRate==1:
        time = tau
    else:
        time = tau * math.ceil(math.log(1-targetProbability)/math.log(1-feasibleRate))
    return time

def ExecuteQA(edges, Group, parameters):
    #QUBO式を作っていく
    gen = VariableGenerator()
    x = gen.array("Binary",shape=(parameters.num_edges))
    #x = Array.create('x', shape=(parameters.num_edges), vartype='BINARY')

    #目的関数、制約関数の設定
    def buildQuboConstraint(x):
        constraints = [
        (sum(Group[c][e] * x[e] for e in range(parameters.num_edges)) - 1) ** 2
        for c in range(parameters.num_const)
        ]
        H = parameters.feed_dict["w_selectEdge"] * sum(constraints)
        return H

    
    #ここから時間計測開始
    anneal_start = time.time()
    prepare_start = time.time()

    #モデルにコンパイルする
    qubo = buildQuboConstraint(x)
    model = Model(qubo)

    prepare_end = time.time()
    prepare_time = prepare_end - prepare_start

    #QAにかける
    # Amplifyを使う
    client = FixstarsClient()
    client.token = "AE/RzuCqswpDg2ZDjkWYWTGDtlBo9HbKSXD"  # Amplify AE のアクセストークン
    client.parameters.timeout = timedelta(milliseconds=1000 * 10)  # タイムアウト 1000 * n ミリ秒
    #print(client.version)

    solve_start = time.time()
    result = solve(model, client, num_solves=parameters.num_reads)
    solve_end = time.time()
    if len(result) == 0:
        raise RuntimeError("At least one of the constraints is not satisfied.")
    #print(len(result))
    total_solve_time_ms = (solve_end - solve_start) * 1000  # ミリ秒に変換

    violation = {'w_selectEdge':0}

    violation_count = 0
    sol_violation_count = 0

    #実行結果を得る
    solution_energies = []

    #ここから下を変更する
    for sol in result.solutions:
        values = sol.values  # これが解の値を持つ amplify.Values オブジェクト
        energy = qubo.evaluate(values)
        solution_energies.append(energy)

        # 変数 'x' の値を取り出す
        x_solution = {e: values[x[e]] for e in range(parameters.num_edges)}

        for c in range(parameters.num_const):
            constraint_sum = 0
            for e in range(parameters.num_edges):
                x_val = values[x[e]]
                constraint_sum += Group[c][e] * x_val
            violation_amount = (constraint_sum - 1)**2
            if violation_amount > 1e-6:  # わずかな数値誤差を許容
                violation['w_selectEdge'] += 1  # 違反カウントを加算（任意の重みを付けてもよい）

        if violation['w_selectEdge'] > 0:
            sol_violation_count += 1

    for penalty_id, count in violation.items():
        if penalty_id != 0:
            violation_count += count

    # 統計情報など
    minimum_cost = min(solution_energies)
    count = solution_energies.count(minimum_cost)
    feasibleSolutionRate = 1 - sol_violation_count / len(result.solutions)

    # TTS に使う平均1回時間（仮に100μsを使用）
    oneExecTime = parameters.annealing_time / 1000  # 単位: 秒

    resultTable = {
        'min': minimum_cost,
        'mean': stats.mean(solution_energies),
        'max': max(solution_energies),
        'feasibleRate': feasibleSolutionRate,
        'time': oneExecTime,
        'TTS': TimeToSolution(oneExecTime, feasibleSolutionRate, 0.999)
    }

    if parameters.printDetails==True:
        print()
        print('[Execution Result]')
        print('Feasible Solution Rate:',feasibleSolutionRate)
        print('Each Violation Count:', violation)
        print('Minimum Cost:', minimum_cost)
        print('Minimum Cost Result Count:', count)
        print()
        print('[Execution Time (ms)]')
        print('prepare_time: ', prepare_time * 1000)
        print('sampling_time: ', total_solve_time_ms)
        print('execution_time/a execution: ', total_solve_time_ms / len(result.solutions))
        print('Time to Solution (TTS): ', TimeToSolution(oneExecTime, feasibleSolutionRate, 0.999))
        #print('total_time: ', prepare_time * 1000+response.info['sampling_time'] / 1000+response.info['execution_time'] / 1000)
        #print('annealing_time: ',anneal_time * 1000)
        print()
        print('[Energy statistics]')
        print('最小値:', min(solution_energies))
        print('最大値:', max(solution_energies))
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
    edges, Group = ImportImputJSON(fileName)

    #AnnealingInfoのインスタンス作成
    parameters = AnnealingInfo(edges, Group)
    parameters.ChangeParameters(num_reads=1000, printDetails=True)
    parameters.Print()

    resultTable = ExecuteQA(edges, Group, parameters)


if __name__ == "__main__":
    Main('chengRW100')