# Лабораторная работа №4

**Студент:** Колганова Елизавета Алексеевна 

**Группа:** 6311-100503D

---

## 1 Цель работы

Модифицировать программу умножения квадратных матриц из лабораторной работы №1 для параллельной работы 1по технологии CUDA. Провести эксперименты с разными размерами матриц и различными конфигурациями сетки блоков.

---

## 2. Теоретические сведения

CUDA — это технология NVIDIA для параллельных вычислений на графическом процессоре. Она позволяет переносить часть вычислений с центрального процессора на видеокарту и за счет этого ускорять выполнение программы.

В данной работе CUDA используется для параллельного умножения матриц. Вычисления выполняются на GPU, а эффективность программы зависит от размера входных данных и выбранной конфигурации блоков.

---

## 3. Описание алгоритма

1. Считать матрицу $A$ из файла `Мат_1.txt`
2. Считать матрицу $B$ из файла `Мат_2.txt`
3. Проверить совпадение размерностей матриц
4. Преобразовать двумерные матрицы в одномерные массивы
5. Выделить память на GPU
6. Скопировать данные матриц $A$ и $B$ из оперативной памяти на GPU
7. Запустить CUDA-ядро для вычисления произведения матриц
8. Выполнить измерение времени работы программы при разных конфигурациях блоков
9. Скопировать результирующую матрицу из памяти GPU обратно в оперативную память
10. Сохранить результат в файл `Multiplication.txt`
11. Вывести в консоль.
---


## 4. Исходный код программы

```cpp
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
```
---
## 5 Характеристики системы

- Процессор: AMD Ryzen 5 5600H with Radeon Graphics

- Количество ядер: 6 физических ядер / 12 логических потоков

- ОЗУ: 16 ГБ 

- ОС: Windows
  
- Видеокарта: NVIDIA GeForce RTX 3050 Laptop GPU


---

## 6 График зависимости времени

![График зависимости времени](time_vs_size_cuda.png)

---

## 7 Анализ результатов

Для исследования зависимости времени выполнения от размера задачи программа запускалась на матрицах разных размеров.

В ходе экспериментов можно использовать размеры:

- 100x100
- 200x200
- 400x400
- 600х600
- 800x800
- 1200x1200
- 1600x1600
- 2000x2000

и размер блоков:
- 8x8
- 16x16
- 32x32

По результатам экспериментов видно, что при увеличении размера матрицы время выполнения растет.

На большинстве тестов лучшей оказалась конфигурация 16x16. Она показала минимальное время для размеров 200, 400, 800, 1200, 1600 и 2000.
Блок 8x8 во всех случаях работает медленнее.
Блок 32x32 на малых размерах дает близкий результат, но на больших матрицах тоже уступает 16x16.

Таким образом, для данной реализации и данной видеокарты наиболее эффективной оказалась конфигурация 16x16.

---

## 9 Вывод

В ходе лабораторной работы была модифицирована программа умножения квадратных матриц для параллельного выполнения с использованием технологии CUDA. Были проведены эксперименты с различными размерами матриц и разными конфигурациями блоков потоков.

Эксперименты показали, что при увеличении размера матрицы время выполнения возрастает, а выбор конфигурации блоков существенно влияет на производительность программы. Наилучшие результаты в большинстве запусков показала конфигурация 16x16, которая оказалась наиболее эффективной для используемой видеокарты NVIDIA GeForce RTX 3050 Laptop GPU.

Таким образом, применение CUDA позволило эффективно распараллелить вычисления, а исследование подтвердило, что правильный выбор размера блока является важным фактором повышения производительности программы

---
