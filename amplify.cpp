#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <numeric> // for std::accumulate
#include <algorithm> // for std::min_element, std::max_element
#include <random> // for random number generation
#include <chrono> // for time measurement
#include <map> // for feed_dict equivalent

// nlohmann/json ライブラリをインクルード
// json.hpp ファイルがプロジェクトのインクルードパスにあることを確認してください。
#include "json.hpp" 

// JSONを扱うためのエイリアス
using json = nlohmann::json;
using namespace std;

// JSONファイルからデータをインポートする関数
// PythonのImportInputJSONに対応
void ImportInputJSON(const string& fileName, vector<vector<int>>& columns, vector<vector<int>>& Table) {
    string columnsPath = "json/" + fileName + "/columns.json";
    string tablePath = "json/" + fileName + "/Table.json";

    ifstream columnsFile(columnsPath);
    if (!columnsFile.is_open()) {
        cerr << "Error: Could not open " << columnsPath << endl;
        exit(1);
    }
    json jColumns;
    columnsFile >> jColumns;
    columns = jColumns.get<vector<vector<int>>>(); // JSON配列をstd::vector<std::string>に変換

    ifstream tableFile(tablePath);
    if (!tableFile.is_open()) {
        cerr << "Error: Could not open " << tablePath << endl;
        exit(1);
    }
    json jTable;
    tableFile >> jTable;
    Table = jTable.get<vector<vector<int>>>(); // JSONの2D配列をstd::vector<std::vector<int>>に変換

    cout << "edges" << endl;
    for (const auto& col_pair : columns) {
        cout << "[" << col_pair[0] << "," << col_pair[1] << "] ";
    }
    cout << endl << endl;

    cout << "Group" << endl;
    for (const auto& row : Table) {
        for (int val : row) {
            cout << val << " ";
        }
        cout << endl;
    }
    cout << endl;
}

// 各種アニーリングパラメータを設定するクラス
// PythonのAnnealingInfoに対応
class AnnealingInfo {
public:
    int num_reads;
    int num_const;
    int num_edges;
    map<string, double> feed_dict; // Pythonのdictをstd::mapで表現
    bool printDetails;

    // コンストラクタ
    AnnealingInfo(const vector<vector<int>>& edges, const vector<vector<int>>& Group) {
        num_reads = 1000;
        num_const = Group.size();
        num_edges = edges.size();
        feed_dict["w_selectEdge"] = 1.0;
        printDetails = false;
        cout << "success for build constructor" << endl;
    }

    // パラメータを表示する関数
    void Print() const {
        cout << endl;
        cout << "#constraints = " << num_const << ", #edges = " << num_edges << endl;
        cout << endl;
        cout << "num_reads : " << num_reads << endl;
        cout << endl;
        cout << "w_selectEdge = " << feed_dict.at("w_selectEdge") << endl;
        cout << endl;
    }

    // アニーリングのパラメータを変更する関数
    void ChangeParameters(int new_num_reads = 1000, double w_selectEdge = 1.0, bool new_printDetails = false) {
        num_reads = new_num_reads;
        feed_dict["w_selectEdge"] = w_selectEdge;
        printDetails = new_printDetails;
    }
};

// TimeToSolutionを計算する関数
// PythonのTimeToSolutionに対応
double TimeToSolution(double tau, double feasibleRate, double targetProbability) {
    if (feasibleRate == 1.0) {
        return tau;
    } else {
        return tau * ceil(log(1.0 - targetProbability) / log(1.0 - feasibleRate));
    }
}

// 実行結果を格納する構造体
struct ResultTable {
    double min_energy;
    double mean_energy;
    double max_energy;
    double feasibleRate;
    double oneExecTime;
    double TTS;
};

// QUBO制約を構築し、エネルギーを計算する関数
// PythonのbuildQuboConstraintに対応
double buildQuboConstraint(const vector<int>& x, const vector<vector<int>>& Group, double w_selectEdge) {
    double H = 0.0;
    for (size_t c = 0; c < Group.size(); ++c) {
        double constraint_sum = 0.0;
        for (size_t e = 0; e < x.size(); ++e) {
            constraint_sum += Group[c][e] * x[e];
        }
        H += w_selectEdge * pow(constraint_sum - 1.0, 2);
    }
    return H;
}

// 量子アニーリングをシミュレートし、結果を返す関数
// PythonのExecuteQAに対応 (アニーリング部分はシミュレーション)
ResultTable ExecuteQA(const vector<vector<int>>& edges, const vector<vector<int>>& Group, const AnnealingInfo& parameters) {
    // 時間計測開始 (シミュレーションの準備時間)
    auto prepare_start = chrono::high_resolution_clock::now();

    // QUBOモデルの準備は、ここではエネルギー計算関数として抽象化
    // amplify.Modelのコンパイルに相当する処理は、C++では直接は行わない

    auto prepare_end = chrono::high_resolution_clock::now();
    double prepare_time = chrono::duration_cast<chrono::milliseconds>(prepare_end - prepare_start).count();

    // QAシミュレーション開始
    auto anneal_start = chrono::high_resolution_clock::now();

    vector<double> solution_energies;
    int feasible_solutions_count = 0;

    // 乱数生成器の初期化
    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<> distrib(0, 1); // 0または1を生成

    for (int i = 0; i < parameters.num_reads; ++i) {
        // ランダムなバイナリ解 x を生成
        vector<int> x_solution(parameters.num_edges);
        for (int e = 0; e < parameters.num_edges; ++e) {
            x_solution[e] = distrib(gen);
        }

        // エネルギーを計算
        double energy = buildQuboConstraint(x_solution, Group, parameters.feed_dict.at("w_selectEdge"));
        solution_energies.push_back(energy);

        // 制約違反をチェック
        int current_solution_violations_count = 0;
        for (int c = 0; c < parameters.num_const; ++c) {
            double constraint_sum = 0.0;
            for (int e = 0; e < parameters.num_edges; ++e) {
                constraint_sum += Group[c][e] * x_solution[e];
            }
            double violation_amount = pow(constraint_sum - 1.0, 2);
            if (violation_amount > 0) {
                current_solution_violations_count++;
            }
        }

        if (current_solution_violations_count == 0) {
            feasible_solutions_count++;
        }
    }

    auto anneal_end = chrono::high_resolution_clock::now();
    double execution_time_simulated = chrono::duration_cast<chrono::milliseconds>(anneal_end - anneal_start).count();
    // Python版のexecution_timeはAmplifyクライアントからの応答時間なので、ここではシミュレーションにかかった時間を使用します。
    // total_timeやresponse_timeは、実際のAmplifyクライアントを使用しないため、ここでは同様にシミュレーション時間とします。
    double total_time_simulated = prepare_time + execution_time_simulated;

    cout << endl;
    cout << "[execution_time (simulated)]" << endl;
    cout << "execution_time:" << execution_time_simulated << endl;
    cout << endl;

    // 統計情報
    double minimum_cost = *min_element(solution_energies.begin(), solution_energies.end());
    int count_min_cost = count(solution_energies.begin(), solution_energies.end(), minimum_cost);
    double feasibleSolutionRate = static_cast<double>(feasible_solutions_count) / parameters.num_reads;

    // 平均1回時間 (シミュレーションなので、総実行時間を読み込み回数で割る)
    double oneExecTime = execution_time_simulated / parameters.num_reads;

    ResultTable resultTable;
    resultTable.min_energy = minimum_cost;
    resultTable.mean_energy = accumulate(solution_energies.begin(), solution_energies.end(), 0.0) / solution_energies.size();
    resultTable.max_energy = *max_element(solution_energies.begin(), solution_energies.end());
    resultTable.feasibleRate = feasibleSolutionRate;
    resultTable.oneExecTime = oneExecTime;
    resultTable.TTS = TimeToSolution(oneExecTime, feasibleSolutionRate, 0.99);

    if (parameters.printDetails) {
        cout << endl;
        cout << "[Execution Result (Simulated)]" << endl;
        cout << "Feasible Solution Rate:" << feasibleSolutionRate << endl;
        cout << "Each Violation Count:" << parameters.num_reads - feasible_solutions_count << endl;
        cout << "Minimum Cost:" << resultTable.min_energy << endl;
        cout << "Minimum Cost Result Count:" << count_min_cost << endl;
        cout << endl;
        cout << "[Execution Time (ms) (Simulated)]" << endl;
        cout << "prepare_time: " << prepare_time << endl;
        cout << "sampling_time (total simulated): " << total_time_simulated << endl;
        cout << "execution_time/a execution: " << resultTable.oneExecTime << endl;
        cout << "Time to Solution (TTS): " << resultTable.TTS << endl;
        cout << endl;
        cout << "[Energy statistics (Simulated)]" << endl;
        cout << "最小値:" << resultTable.min_energy << endl;
        cout << "最大値:" << resultTable.max_energy << endl;
        // 平均値、中央値、分散、標準偏差、パーセンタイルは、numpyやstatisticsライブラリの直接のC++対応がないため、
        // 必要であれば手動で実装するか、外部の統計ライブラリを使用する必要があります。
        // ここでは、Python版でコメントアウトされている部分と同様に、主要な統計情報のみ表示します。
    }

    return resultTable;
}

// メイン関数
int main() {
    string fileName = "chengRW100"; // JSONファイル名

    vector<vector<int>> edges;
    vector<vector<int>> Group;

    ImportInputJSON(fileName, edges, Group);

    // AnnealingInfoのインスタンス作成
    AnnealingInfo parameters(edges, Group);
    parameters.ChangeParameters(1000, 1.0, true); // num_reads=1000, w_selectEdge=1, printDetails=true
    parameters.Print();

    ExecuteQA(edges, Group, parameters);

    return 0;
}
