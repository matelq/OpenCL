#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_HPP_ENABLE_EXCEPTIONS
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120

#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.hpp>
#else
#include <CL/cl2.hpp>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

#include "linear-algebra.hh"

using clock_type = std::chrono::high_resolution_clock;
using duration = clock_type::duration;
using time_point = clock_type::time_point;

double bandwidth(int n, time_point t0, time_point t1) {
    using namespace std::chrono;
    const auto dt = duration_cast<microseconds>(t1-t0).count();
    if (dt == 0) { return 0; }
    return ((n+n+n)*sizeof(float)*1e-9)/(dt*1e-6);
}

void print(const char* name, std::array<duration,5> dt, std::array<double,2> bw) {
    using namespace std::chrono;
    std::cout << std::setw(19) << name;
    for (size_t i=0; i<5; ++i) {
        std::stringstream tmp;
        tmp << duration_cast<microseconds>(dt[i]).count() << "us";
        std::cout << std::setw(20) << tmp.str();
    }
    for (size_t i=0; i<2; ++i) {
        std::stringstream tmp;
        tmp << bw[i] << "GB/s";
        std::cout << std::setw(20) << tmp.str();
    }
    std::cout << '\n';
}

void print_column_names() {
    std::cout << std::setw(19) << "function";
    std::cout << std::setw(20) << "OpenMP";
    std::cout << std::setw(20) << "OpenCL total";
    std::cout << std::setw(20) << "OpenCL copy-in";
    std::cout << std::setw(20) << "OpenCL kernel";
    std::cout << std::setw(20) << "OpenCL copy-out";
    std::cout << std::setw(20) << "OpenMP bandwidth";
    std::cout << std::setw(20) << "OpenCL bandwidth";
    std::cout << '\n';
}

struct OpenCL {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::Program program;
    cl::CommandQueue queue;
};

void profile_vector_times_vector(int n, OpenCL& opencl) {
    auto a = random_vector<float>(n);
    auto b = random_vector<float>(n);
    Vector<float> result(n), expected_result(n);
    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "vector_times_vector");
    auto t0 = clock_type::now();
    vector_times_vector(a, b, expected_result);
    auto t1 = clock_type::now();
    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);
    cl::Buffer d_b(opencl.queue, begin(b), end(b), true);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, result.size()*sizeof(float));
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    opencl.queue.flush();
    auto t2 = clock_type::now();
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(n), cl::NullRange);
    opencl.queue.flush();
    auto t3 = clock_type::now();
    cl::copy(opencl.queue, d_result, begin(result), end(result));
    auto t4 = clock_type::now();
    verify_vector(expected_result, result);
    print("vector-times-vector",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n+n+n, t0, t1), bandwidth(n+n+n, t2, t3)});
}

void profile_matrix_times_vector(int n, OpenCL& opencl) {
    // Создание случайной матрицы n×n и вектора размера n
    auto a = random_matrix<float>(n,n);
    auto b = random_vector<float>(n);
    Vector<float> result(n), expected_result(n);

    // Очистка очереди команд перед началом измерений
    opencl.queue.flush();

    // Создание OpenCL ядра из скомпилированной программы
    cl::Kernel kernel(opencl.program, "matrix_times_vector");

    // === Замер времени OpenMP версии ===
    auto t0 = clock_type::now();
    matrix_times_vector(a, b, expected_result);  // CPU версия для сравнения
    auto t1 = clock_type::now();

    // === OpenCL: Копирование данных на GPU (copy-in) ===
    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);    // true = read-only
    cl::Buffer d_b(opencl.queue, begin(b), end(b), true);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, result.size()*sizeof(float));

    // Установка аргументов ядра
    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    kernel.setArg(3, cl::Local(n * sizeof(float)));  // Локальная память для вектора b
    kernel.setArg(4, n);

    opencl.queue.flush();
    auto t2 = clock_type::now();  // Конец copy-in - ДОБАВИТЬ ЭТУ СТРОКУ

    // OpenCl запуск ядра с work-group размером 256
    const int local_size = 256;
    int global_size = ((n + local_size - 1) / local_size) * local_size;
    opencl.queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(global_size), cl::NDRange(local_size));
    opencl.queue.finish();
    auto t3 = clock_type::now();
    
    // Копирование результата обратно на CPU (copy-out) ===
    cl::copy(opencl.queue, d_result, begin(result), end(result));
    auto t4 = clock_type::now();  // Конец copy-out

    // Проверка корректности результата
    verify_vector(expected_result, result, 1e-1f);

    // Вывод результатов замеров
    print("matrix-times-vector",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n*n+n+n, t0, t1), bandwidth(n*n+n+n, t2, t3)});
}

// Размер тайла для оптимизации доступа к памяти (16×16 = 256 элементов)
constexpr int TILE_SIZE = 16;

void profile_matrix_times_matrix(int n, OpenCL& opencl) {
    auto a = random_matrix<float>(n,n);
    auto b = random_matrix<float>(n,n);
    Matrix<float> result(n,n), expected_result(n,n);

    opencl.queue.flush();
    cl::Kernel kernel(opencl.program, "matrix_times_matrix");

    auto t0 = clock_type::now();
    matrix_times_matrix(a, b, expected_result);
    auto t1 = clock_type::now();

    cl::Buffer d_a(opencl.queue, begin(a), end(a), true);
    cl::Buffer d_b(opencl.queue, begin(b), end(b), true);
    cl::Buffer d_result(opencl.context, CL_MEM_READ_WRITE, n*n*sizeof(float));

    kernel.setArg(0, d_a);
    kernel.setArg(1, d_b);
    kernel.setArg(2, d_result);
    kernel.setArg(3, n);

    opencl.queue.flush();
    auto t2 = clock_type::now();

    // Глобальный размер должен быть кратен TILE_SIZE для корректной работы локальных рабочих групп
    int global_size = ((n + TILE_SIZE - 1) / TILE_SIZE) * TILE_SIZE;
    opencl.queue.enqueueNDRangeKernel(
        kernel,
        cl::NullRange,
        cl::NDRange(global_size, global_size),
        cl::NDRange(TILE_SIZE, TILE_SIZE)
    );
    opencl.queue.flush();
    auto t3 = clock_type::now();

    cl::copy(opencl.queue, d_result, begin(result), end(result));
    auto t4 = clock_type::now();

    verify_matrix(expected_result, result, 1e-1f);

    print("matrix-times-matrix",
          {t1-t0,t4-t1,t2-t1,t3-t2,t4-t3},
          {bandwidth(n*n+n*n+n*n, t0, t1), bandwidth(n*n+n*n+n*n, t2, t3)});
}

void opencl_main(OpenCL& opencl) {
    using namespace std::chrono;
    print_column_names();
    profile_vector_times_vector(1024*1024*10, opencl);
    profile_matrix_times_vector(1024*10, opencl);
    profile_matrix_times_matrix(1024, opencl);
}

const std::string src = R"(

#define TILE_SIZE 16

kernel void vector_times_vector(global float* a,
                                global float* b,
                                global float* result) {
    const int i = get_global_id(0);
    result[i] = a[i] * b[i];
}

kernel void matrix_times_vector(global const float* a, // Матрица A (n×n)
                                global const float* b, // Вектор b (n)
                                global float* result, // Результат (n)
                                local float* local_b, // Локальная память для кэширования вектора b
                                const int n) { // Размер
    const int i = get_global_id(0);
    const int local_id = get_local_id(0);
    const int local_size = get_local_size(0);

    // Проверка границ
    if (i >= n) return;

    // Совместная загрузка вектора b в локальную память
    // Каждый work-item загружает несколько элементов
    for (int idx = local_id; idx < n; idx += local_size) {
        local_b[idx] = b[idx];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Вычисляем скалярное произведение i-й строки матрицы A на вектор b
    float sum = 0.0f;
    
    // Используем векторизацию для чтения матрицы A (4 элемента за раз)
    int j = 0;
    for (; j + 3 < n; j += 4) {
        float4 a_vec = vload4(0, &a[i * n + j]);
        float4 b_vec = vload4(0, &local_b[j]);
        sum += dot(a_vec, b_vec);
    }
    
    // Обработка остатка
    for (; j < n; ++j) {
        sum += a[i * n + j] * local_b[j];
    }
    
    result[i] = sum;
}


kernel void matrix_times_matrix(global const float* a,
                                global const float* b,
                                global float* result,
                                const int n) {

    local float tile_a[TILE_SIZE][TILE_SIZE];
    local float tile_b[TILE_SIZE][TILE_SIZE];

    const int row = get_global_id(0);
    const int col = get_global_id(1);
    const int local_row = get_local_id(0);
    const int local_col = get_local_id(1);

    float sum = 0.0f;
    const int num_tiles = (n + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t) {
        // Загрузка тайлов в локальную память
        int a_col = t * TILE_SIZE + local_col;
        if (row < n && a_col < n) {
            tile_a[local_row][local_col] = a[row * n + a_col];
        } else {
            tile_a[local_row][local_col] = 0.0f;
        }

        int b_row = t * TILE_SIZE + local_row;
        if (b_row < n && col < n) {
            tile_b[local_row][local_col] = b[b_row * n + col];
        } else {
            tile_b[local_row][local_col] = 0.0f;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // Вычисление частичного произведения тайлов
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += tile_a[local_row][k] * tile_b[k][local_col];
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row < n && col < n) {
        result[row * n + col] = sum;
    }
}

)";

int main() {
    try {
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        if (platforms.empty()) {
            std::cerr << "Unable to find OpenCL platforms\n";
            return 1;
        }
        cl::Platform platform = platforms[0];
        std::clog << "Platform name: " << platform.getInfo<CL_PLATFORM_NAME>() << '\n';
        cl_context_properties properties[] =
            { CL_CONTEXT_PLATFORM, (cl_context_properties)platform(), 0};
        cl::Context context(CL_DEVICE_TYPE_GPU, properties);
        std::vector<cl::Device> devices = context.getInfo<CL_CONTEXT_DEVICES>();
        cl::Device device = devices[0];
        std::clog << "Device name: " << device.getInfo<CL_DEVICE_NAME>() << '\n';
        cl::Program program(context, src);
        try {
            program.build(devices);
        } catch (const cl::Error& err) {
            for (const auto& device : devices) {
                std::string log = program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device);
                std::cerr << log;
            }
            throw;
        }
        cl::CommandQueue queue(context, device);
        OpenCL opencl{platform, device, context, program, queue};
        opencl_main(opencl);
    } catch (const cl::Error& err) {
        std::cerr << "OpenCL error in " << err.what() << '(' << err.err() << ")\n";
        std::cerr << "Search cl.h file for error code (" << err.err()
            << ") to understand what it means:\n";
        std::cerr << "https://github.com/KhronosGroup/OpenCL-Headers/blob/master/CL/cl.h\n";
        return 1;
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        return 1;
    }
    return 0;
}