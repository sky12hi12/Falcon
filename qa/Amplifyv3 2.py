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

        #print(f"annealing_time : {self.annealing_time}")
        print(f"num_reads : {self.num_reads}")
        print()

        print(f"w_selectEdge = {self.feed_dict['w_selectEdge']}")
        print()

        #print(self.num_reads*self.annealing_time)
    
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

    prepare_end = time.time()
    prepare_time = prepare_end - prepare_start

    #QAにかける
    # Amplifyを使う
    client = FixstarsClient()
    client.token = "AE/RzuCqswpDg2ZDjkWYWTGDtlBo9HbKSXD"  # ローカル環境等で使用する場合は、Amplify AE のアクセストークンを入力してください。
    client.parameters.timeout = timedelta(milliseconds= 50)  # 無料プランでは10秒まで
    #タイムアウトを変えてみて、性能を測ってみる
    #feasible rateが変化する境目を探してみる
    #parameters.num_reads * parameters.annealing_time
    #print(client.version)
    #client.parameters.outputs.num_outputs = 0  # 発見した全ての解を返す

    solve_start = time.time()
    result = solve(model, client, num_solves=parameters.num_reads)
    solve_end = time.time()
    if len(result.solutions) == 0:
        raise RuntimeError("At least one of the constraints is not satisfied.")
    total_solve_time_ms = (solve_end - solve_start) * 1000  # ミリ秒に変換
    execution_time = result.execution_time.total_seconds() * 1000 #実行時間をmsで取得
    response_time = result.response_time.total_seconds() * 1000
    total_time = result.total_time.total_seconds() * 1000
    exectime2 = total_time - response_time
    print('[executon_time]')
    print(f"execution_time:{execution_time}")
    print(f"exectime2:{exectime2}")
    print(f"total_time:{total_time}")
    print(f"time():{total_solve_time_ms}")
    print()

    #実行結果を得る
    solution_energies = []
    feasible_solutions_count = 0

    #ここから下を変更する
    for sol in result.solutions:
        values = sol.values  # これが解の値を持つ amplify.Values オブジェクト
        print(values)
        energy = qubo.evaluate(values)
        solution_energies.append(energy)

        # 変数 'x' の値を取り出す方法は以下のように
        x_solution = {e: values[x[e]] for e in range(parameters.num_edges)}

        current_solution_violations_count = 0
        for c in range(parameters.num_const):
            constraint_sum = 0
            for e in range(parameters.num_edges):
                x_val = values[x[e]]
                constraint_sum += Group[c][e] * x_val
            violation_amount = (constraint_sum - 1)**2
            if violation_amount > 1e-6: # わずかな数値誤差を許容
                current_solution_violations_count += 1
        
        if current_solution_violations_count == 0:
            feasible_solutions_count += 1

    # 統計情報など
    minimum_cost = min(solution_energies)
    count = solution_energies.count(minimum_cost)
    feasibleSolutionRate = feasible_solutions_count / len(result.solutions)

    # TTS に使う平均1回時間
    #oneExecTime = total_solve_time_ms / len(result.solutions)  # 単位:ミリ秒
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
        print('Each Violation Count:', parameters.num_reads - feasible_solutions_count)
        print('Minimum Cost:', resultTable['min'])
        print('Minimum Cost Result Count:', count)
        print()
        print('[Execution Time (ms)]')
        print('prepare_time: ', prepare_time * 1000)
        print('sampling_time: ', total_time)
        print('execution_time/a execution: ', resultTable['time'])
        print('Time to Solution (TTS): ', resultTable['TTS'])
        #print('total_time: ', prepare_time * 1000+response.info['sampling_time'] / 1000+response.info['execution_time'] / 1000)
        #print('annealing_time: ',anneal_time * 1000)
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
    edges, Group = ImportImputJSON(fileName)

    #AnnealingInfoのインスタンス作成
    parameters = AnnealingInfo(edges, Group)
    parameters.ChangeParameters(num_reads=10, printDetails=True)
    parameters.Print()

    ExecuteQA(edges, Group, parameters)


if __name__ == "__main__":
    Main('chengRW100')