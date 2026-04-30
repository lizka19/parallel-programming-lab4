#include <iostream>
#include <vector>
#include <fstream>
#include <iomanip>
#include <ctime>
#include <cstdlib>
#include <cuda_runtime.h>

using namespace std;

void Write_Matrix(const string& str, size_t rows, size_t cols)
{
    vector<vector<int>> m(rows, vector<int>(cols));

    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            m[i][j] = rand() % 1000;
        }
    }

    ofstream data(str);
    if (!data.is_open()) {
        cerr << "Не удалось открыть файл для записи: " << str << endl;
        return;
    }

    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            data << setw(6) << m[i][j];
        }
        data << endl;
    }

    data.close();
}

void Read_Matrix(vector<vector<int>>& m, size_t rows, size_t cols, const string& str)
{
    m.assign(rows, vector<int>(cols));

    ifstream data(str);
    if (!data.is_open()) {
        cerr << "Не удалось открыть файл для чтения: " << str << endl;
        return;
    }

    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            data >> m[i][j];
        }
    }

    data.close();
}

void Write_Res(const string& str, const vector<vector<int>>& res)
{
    ofstream data(str);
    if (!data.is_open()) {
        cerr << "Не удалось открыть файл для записи: " << str << endl;
        return;
    }

    for (size_t i = 0; i < res.size(); i++) {
        for (size_t j = 0; j < res[i].size(); j++) {
            data << setw(10) << res[i][j];
        }
        data << endl;
    }

    data.close();
}

__global__ void MatrixMulKernel(const int* A, const int* B, int* C, int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        int sum = 0;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

int main()
{
    srand(static_cast<unsigned int>(time(nullptr)));

    vector<int> sizes = {200, 400, 800, 1200, 1600, 2000};
    vector<int> block_sizes = {8, 16, 32};

    ifstream check("Stats_cuda.txt");
    if (!check.good()) {
        ofstream stats_header("Stats_cuda.txt");
        if (stats_header.is_open()) {
            stats_header << "N;block_x;block_y;time_ms;ops" << endl;
            stats_header.close();
        }
    }
    check.close();

    for (int N : sizes) {
        size_t row = N, col = N;

        Write_Matrix("Mat_1.txt", row, col);
        Write_Matrix("Mat_2.txt", row, col);

        vector<vector<int>> A2D, B2D, C2D(row, vector<int>(col, 0));
        Read_Matrix(A2D, row, col, "Mat_1.txt");
        Read_Matrix(B2D, row, col, "Mat_2.txt");

        vector<int> A(N * N), B(N * N), C(N * N);

        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                A[i * N + j] = A2D[i][j];
                B[i * N + j] = B2D[i][j];
            }
        }

        int* d_A = nullptr;
        int* d_B = nullptr;
        int* d_C = nullptr;

        cudaMalloc((void**)&d_A, N * N * sizeof(int));
        cudaMalloc((void**)&d_B, N * N * sizeof(int));
        cudaMalloc((void**)&d_C, N * N * sizeof(int));

        cudaMemcpy(d_A, A.data(), N * N * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B.data(), N * N * sizeof(int), cudaMemcpyHostToDevice);

        for (int block_size : block_sizes) {
            dim3 threads(block_size, block_size);
            dim3 blocks((N + threads.x - 1) / threads.x,
                        (N + threads.y - 1) / threads.y);

            cudaEvent_t start, stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);

            cudaEventRecord(start);
            MatrixMulKernel<<<blocks, threads>>>(d_A, d_B, d_C, N);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);

            float time_ms = 0.0f;
            cudaEventElapsedTime(&time_ms, start, stop);

            cudaMemcpy(C.data(), d_C, N * N * sizeof(int), cudaMemcpyDeviceToHost);

            long long ops = 2LL * N * N * N;

            for (int i = 0; i < N; i++) {
                for (int j = 0; j < N; j++) {
                    C2D[i][j] = C[i * N + j];
                }
            }

            Write_Res("Multiplication_cuda.txt", C2D);

            cout << "Размер: " << N << "x" << N
                 << ", блок: " << block_size << "x" << block_size
                 << ", время (ms): " << time_ms
                 << ", операций: " << ops << endl;

            ofstream stats("Stats_cuda.txt", ios::app);
            if (stats.is_open()) {
                stats << N << ';'
                      << block_size << ';'
                      << block_size << ';'
                      << static_cast<long long>(time_ms) << ';'
                      << ops << endl;
                stats.close();
            } else {
                cerr << "Не удалось открыть Stats_cuda.txt для записи" << endl;
            }

            cudaEventDestroy(start);
            cudaEventDestroy(stop);
        }

        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }

    return 0;
}
