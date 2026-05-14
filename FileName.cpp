#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>

using namespace std;

/* ==================== 线性代数基础模块 ==================== */

// 矩阵转置：A (m×n) → A^T (n×m)
vector<vector<double>> transpose(const vector<vector<double>>& A) {
    int m = A.size();
    int n = A[0].size();
    vector<vector<double>> AT(n, vector<double>(m));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            AT[j][i] = A[i][j];
    return AT;
}

// 矩阵乘法：C = A * B
vector<vector<double>> matMul(const vector<vector<double>>& A,
    const vector<vector<double>>& B) {
    int m = A.size(), p = A[0].size(), n = B[0].size();
    vector<vector<double>> C(m, vector<double>(n, 0.0));
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < p; ++k)
            for (int j = 0; j < n; ++j)
                C[i][j] += A[i][k] * B[k][j];
    return C;
}

// 矩阵-向量乘法：y = A * x
vector<double> matVecMul(const vector<vector<double>>& A,
    const vector<double>& x) {
    int m = A.size(), n = A[0].size();
    vector<double> y(m, 0.0);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            y[i] += A[i][j] * x[j];
    return y;
}

// 向量点积
double dotProduct(const vector<double>& a, const vector<double>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        sum += a[i] * b[i];
    return sum;
}

// 向量L2范数
double l2Norm(const vector<double>& v) {
    return sqrt(dotProduct(v, v));
}

// 高斯消元法求解线性方程组（含列主元选取）
// 求解 Ax = b，返回解向量；若矩阵奇异，返回空向量
vector<double> gaussElimination(vector<vector<double>> A, vector<double> b) {
    int n = A.size();
    const double EPS = 1e-12;

    // 构建增广矩阵
    for (int i = 0; i < n; ++i)
        A[i].push_back(b[i]);

    // 前向消元
    for (int k = 0; k < n; ++k) {
        // 列主元选取
        int maxRow = k;
        for (int i = k + 1; i < n; ++i)
            if (abs(A[i][k]) > abs(A[maxRow][k]))
                maxRow = i;

        // 奇异检测
        if (abs(A[maxRow][k]) < EPS)
            return vector<double>();  // 返回空向量表示失败

        // 行交换
        swap(A[k], A[maxRow]);

        // 消元
        for (int i = k + 1; i < n; ++i) {
            double factor = A[i][k] / A[k][k];
            for (int j = k; j <= n; ++j)
                A[i][j] -= factor * A[k][j];
        }
    }

    // 回代求解
    vector<double> x(n);
    for (int i = n - 1; i >= 0; --i) {
        x[i] = A[i][n];
        for (int j = i + 1; j < n; ++j)
            x[i] -= A[i][j] * x[j];
        x[i] /= A[i][i];
    }

    return x;
}

/* ==================== Tikhonov求解核心 ==================== */

// Tikhonov正则化求解：给定lambda，求解 (A^T A + lambda^2 I) x = A^T b
vector<double> tikhonovSolve(const vector<vector<double>>& A,
    const vector<double>& b,
    double lambda) {
    int m = A.size();
    int n = A[0].size();

    // 计算 A^T A（利用对称性优化）
    vector<vector<double>> ATA(n, vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < m; ++k)
                sum += A[k][i] * A[k][j];
            ATA[i][j] = ATA[j][i] = sum;
        }
    }

    // 添加正则化项 lambda^2 * I
    double lambdaSq = lambda * lambda;
    for (int i = 0; i < n; ++i)
        ATA[i][i] += lambdaSq;

    // 计算 A^T b
    vector<double> ATb(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < m; ++k)
            ATb[i] += A[k][i] * b[k];

    // 求解正规方程
    return gaussElimination(ATA, ATb);
}

// 计算残差范数 ||Ax - b||_2
double residualNorm(const vector<vector<double>>& A,
    const vector<double>& x,
    const vector<double>& b) {
    vector<double> Ax = matVecMul(A, x);
    double sum = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        double diff = Ax[i] - b[i];
        sum += diff * diff;
    }
    return sqrt(sum);
}

// 计算解范数 ||x||_2
double solutionNorm(const vector<double>& x) {
    return l2Norm(x);
}

/* ==================== 参数选择方法 ==================== */

// DP方法（Discrepancy Principle）：已知噪声水平epsilon
double discrepancyPrinciple(const vector<vector<double>>& A,
    const vector<double>& b,
    double epsilon) {
    double lambdaMin = 1e-10;
    double lambdaMax = 1.0;
    const double TOL = 1e-6;
    const int MAX_ITER = 100;

    // 动态扩展lambdaMax
    while (true) {
        vector<double> x = tikhonovSolve(A, b, lambdaMax);
        if (x.empty()) return -1.0;  // 求解失败

        double res = residualNorm(A, x, b);
        if (res <= epsilon || lambdaMax > 1e12) break;
        lambdaMax *= 10.0;
    }

    // 二分搜索
    for (int iter = 0; iter < MAX_ITER; ++iter) {
        double lambdaMid = (lambdaMin + lambdaMax) / 2.0;
        vector<double> x = tikhonovSolve(A, b, lambdaMid);
        if (x.empty()) return -1.0;

        double res = residualNorm(A, x, b);

        if (abs(res - epsilon) < TOL * epsilon)
            return lambdaMid;

        if (res > epsilon)
            lambdaMin = lambdaMid;
        else
            lambdaMax = lambdaMid;
    }

    return (lambdaMin + lambdaMax) / 2.0;
}

// L-Curve拐角方法：未知噪声水平（简化实现）
double lCurveMethod(const vector<vector<double>>& A,
    const vector<double>& b) {
    const int N = 100;           // 采样点数
    const double LOG_MIN = -6.0;  // log10(lambda_min)
    const double LOG_MAX = 6.0;   // log10(lambda_max)

    // 预计算 A^T A 和 A^T b（复用中间结果）
    int m = A.size(), n = A[0].size();
    vector<vector<double>> ATA(n, vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < m; ++k)
                sum += A[k][i] * A[k][j];
            ATA[i][j] = ATA[j][i] = sum;
        }
    }
    vector<double> ATb(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < m; ++k)
            ATb[i] += A[k][i] * b[k];

    // 生成对数均匀分布的lambda候选值
    vector<double> lambdas(N);
    double dLog = (LOG_MAX - LOG_MIN) / (N - 1);
    for (int i = 0; i < N; ++i)
        lambdas[i] = pow(10.0, LOG_MIN + i * dLog);

    // 批量计算各lambda对应的残差范数和解范数
    vector<double> residuals(N), norms(N);
    for (int i = 0; i < N; ++i) {
        // 构建正则化矩阵并求解
        vector<vector<double>> M = ATA;
        double lambdaSq = lambdas[i] * lambdas[i];
        for (int j = 0; j < n; ++j)
            M[j][j] += lambdaSq;

        vector<double> x = gaussElimination(M, ATb);
        if (x.empty()) {
            residuals[i] = 1e300;
            norms[i] = 0.0;
            continue;
        }

        residuals[i] = residualNorm(A, x, b);
        norms[i] = solutionNorm(x);
    }

    // 对数坐标转换
    vector<double> logRes(N), logNorm(N);
    for (int i = 0; i < N; ++i) {
        logRes[i] = log10(residuals[i]);
        logNorm[i] = log10(norms[i]);
    }

    // 计算曲率（简化有限差分公式）
    double maxCurvature = -1.0;
    int bestIdx = 1;

    for (int i = 1; i < N - 1; ++i) {
        // 一阶差分
        double dr = logRes[i + 1] - logRes[i - 1];
        double ds = logNorm[i + 1] - logNorm[i - 1];

        // 二阶差分
        double d2r = logRes[i + 1] - 2.0 * logRes[i] + logRes[i - 1];
        double d2s = logNorm[i + 1] - 2.0 * logNorm[i] + logNorm[i - 1];

        // 曲率公式
        double denom = pow(dr * dr + ds * ds, 1.5);
        if (denom < 1e-15) continue;

        double curvature = abs(d2r * ds - d2s * dr) / denom;

        if (curvature > maxCurvature) {
            maxCurvature = curvature;
            bestIdx = i;
        }
    }

    // 若曲率均接近零，返回使残差与解范数乘积最小的lambda
    if (maxCurvature < 1e-10) {
        double minProduct = 1e300;
        for (int i = 0; i < N; ++i) {
            double product = residuals[i] * norms[i];
            if (product < minProduct) {
                minProduct = product;
                bestIdx = i;
            }
        }
    }

    return lambdas[bestIdx];
}

/* ==================== 主程序 ==================== */

int main() {
    // 设置输出精度
    cout << scientific << setprecision(8);

    // 读取矩阵维度
    int m, n;
    cout << "请输入矩阵的行数 m: ";
    cin >> m;
    cout << "请输入矩阵的列数 n: ";
    cin >> n;

    if (m <= 0 || n <= 0 || m < n) {
        cerr << "错误：矩阵维度无效（要求 m >= n > 0）" << endl;
        return 1;
    }

    // 读取矩阵元素
    vector<vector<double>> A(m, vector<double>(n));
    cout << "请输入矩阵 A 的元素（按行输入，共 " << m << " 行，每行 " << n << " 个）:" << endl;
    for (int i = 0; i < m; ++i) {
        cout << "第" << (i + 1) << "行: ";
        for (int j = 0; j < n; ++j)
            cin >> A[i][j];
    }

    // 读取观测向量b（扰动后的解）
    vector<double> b(m);
    cout << "请输入观测向量 b（" << m << " 个元素）:" << endl;
    for (int i = 0; i < m; ++i)
        cin >> b[i];

    // 判断噪声水平是否已知
    int known;
    cout << "是否已知噪声水平? (1=是, 0=否): ";
    cin >> known;

    double lambdaOpt;

    if (known == 1) {
        double epsilon;
        cout << "请输入噪声水平 ε: ";
        cin >> epsilon;
        lambdaOpt = discrepancyPrinciple(A, b, epsilon);
        if (lambdaOpt < 0) {
            cerr << "错误：DP方法求解失败" << endl;
            return 1;
        }
    }
    else {
        lambdaOpt = lCurveMethod(A, b);
        if (lambdaOpt < 0) {
            cerr << "错误：L-Curve方法求解失败" << endl;
            return 1;
        }
    }

    // 计算最优正则化解
    vector<double> xOpt = tikhonovSolve(A, b, lambdaOpt);
    if (xOpt.empty()) {
        cerr << "错误：最终求解失败" << endl;
        return 1;
    }

    // 输出结果（严格限定为两项）
    cout << "\n最优正则化参数 lambda: " << lambdaOpt << endl;
    cout << "\n正则化后的解:" << endl;
    for (double val : xOpt)
        cout << " " << val << endl;

    return 0;
}