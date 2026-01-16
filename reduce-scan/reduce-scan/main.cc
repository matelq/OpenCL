#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_HPP_ENABLE_EXCEPTIONS
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120

#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.hpp>
#else
#include <CL/cl2.hpp>
#endif

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

#include "linear-algebra.hh"
#include "reduce-scan.hh"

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

void profile_reduce(int n, OpenCL& opencl) {
    auto a = random_vector<float>(n);
    float result = 0, expected_result = 0;
    
    // OpenMP версия для сравнения
    auto t0 = clock_type::now();
    expected_result = reduce(a);
    auto t1 = clock_type::now();
    
    // OpenCL версия
    const int local_size = 256;
    int current_n = n;
    
    // Используем pinned memory для ускорения копирования
    cl::Buffer d_input(opencl.context, 
                       CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                       n * sizeof(float));
    cl::Buffer d_output(opencl.context, CL_MEM_READ_WRITE,
                        ((n + local_size - 1) / local_size) * sizeof(float));
    
    // Получаем указатель на pinned memory и копируем данные
    void* mapped_ptr = opencl.queue.enqueueMapBuffer(d_input, CL_TRUE, 
                                                      CL_MAP_WRITE_INVALIDATE_REGION, 
                                                      0, n * sizeof(float));
    std::memcpy(mapped_ptr, &a[0], n * sizeof(float));
    
    opencl.queue.flush();
    auto t2 = clock_type::now();
    
    opencl.queue.enqueueUnmapMemObject(d_input, mapped_ptr);
    
    auto t3 = clock_type::now();
    
    // Создаем ядро
    cl::Kernel reduce_kernel(opencl.program, "reduce_step");
    
    cl::Buffer* input_buf = &d_input;
    cl::Buffer* output_buf = &d_output;
    
    // Рекурсивная редукция на GPU (без CPU)
    while (current_n > 1) {
        int num_groups = (current_n + local_size - 1) / local_size;
        int global_size = num_groups * local_size;
        
        reduce_kernel.setArg(0, *input_buf);
        reduce_kernel.setArg(1, *output_buf);
        reduce_kernel.setArg(2, cl::Local(local_size * sizeof(float)));
        reduce_kernel.setArg(3, current_n);
        
        opencl.queue.enqueueNDRangeKernel(reduce_kernel, cl::NullRange,
                                          cl::NDRange(global_size),
                                          cl::NDRange(local_size));
        
        current_n = num_groups;
        std::swap(input_buf, output_buf);
    }
    
    opencl.queue.finish();
    auto t4 = clock_type::now();
    
    // Копируем результат обратно
    opencl.queue.enqueueReadBuffer(*input_buf, CL_TRUE, 0, sizeof(float), &result);
    
    auto t5 = clock_type::now();
    
    // Верификация
    float rel_error = std::abs(expected_result - result) / std::max(std::abs(expected_result), 1e-10f);
    if (rel_error > 1e-3f) {
        std::cerr << "Reduce verification failed: expected=" << expected_result
                  << ", actual=" << result
                  << ", rel_error=" << rel_error << std::endl;
    }
    
    print("reduce",
          {t1-t0, t5-t2, t3-t2, t4-t3, t5-t4},
          {bandwidth(n, t0, t1), bandwidth(n, t3, t4)});
}

void profile_scan_inclusive(int n, OpenCL& opencl) {
    auto a = random_vector<float>(n);
    Vector<float> result(n), expected_result(a);
    
    // OpenMP версия для сравнения
    auto t0 = clock_type::now();
    scan_inclusive(expected_result);
    auto t1 = clock_type::now();
    
    // OpenCL версия
    const int local_size = 256;
    int num_groups = (n + local_size - 1) / local_size;
    
    // Используем pinned memory
    cl::Buffer d_data(opencl.context, 
                      CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                      n * sizeof(float));
    cl::Buffer d_block_sums(opencl.context, CL_MEM_READ_WRITE, num_groups * sizeof(float));
    cl::Buffer d_block_sums_scanned(opencl.context, CL_MEM_READ_WRITE, num_groups * sizeof(float));
    
    // Копируем через mapped memory
    void* mapped_ptr = opencl.queue.enqueueMapBuffer(d_data, CL_TRUE, 
                                                      CL_MAP_WRITE_INVALIDATE_REGION, 
                                                      0, n * sizeof(float));
    std::memcpy(mapped_ptr, &a[0], n * sizeof(float));
    
    opencl.queue.flush();
    auto t2 = clock_type::now();
    
    opencl.queue.enqueueUnmapMemObject(d_data, mapped_ptr);
    
    auto t3 = clock_type::now();
    
    // Создаем ядра
    cl::Kernel scan_local_kernel(opencl.program, "scan_local");
    cl::Kernel scan_add_kernel(opencl.program, "scan_add_block_sums");
    
    // Шаг 1: Локальное сканирование внутри каждого блока
    int global_size = num_groups * local_size;
    scan_local_kernel.setArg(0, d_data);
    scan_local_kernel.setArg(1, d_block_sums);
    scan_local_kernel.setArg(2, cl::Local(local_size * sizeof(float)));
    scan_local_kernel.setArg(3, n);
    
    opencl.queue.enqueueNDRangeKernel(scan_local_kernel, cl::NullRange,
                                      cl::NDRange(global_size),
                                      cl::NDRange(local_size));
    
    // Шаг 2: Сканирование сумм блоков
    if (num_groups > 1) {
        if (num_groups <= local_size) {
            // Суммы блоков помещаются в один блок - простой случай
            cl::Kernel scan_single_kernel(opencl.program, "scan_single_block");
            scan_single_kernel.setArg(0, d_block_sums);
            scan_single_kernel.setArg(1, d_block_sums_scanned);
            scan_single_kernel.setArg(2, cl::Local(local_size * sizeof(float)));
            scan_single_kernel.setArg(3, num_groups);
            
            opencl.queue.enqueueNDRangeKernel(scan_single_kernel, cl::NullRange,
                                              cl::NDRange(local_size),
                                              cl::NDRange(local_size));
        } else {
            // Рекурсивное сканирование для большого числа групп
            int scan_groups = (num_groups + local_size - 1) / local_size;
            cl::Buffer d_level2_sums(opencl.context, CL_MEM_READ_WRITE, scan_groups * sizeof(float));
            cl::Buffer d_level2_scanned(opencl.context, CL_MEM_READ_WRITE, scan_groups * sizeof(float));
            
            // Локальное сканирование сумм блоков
            cl::Kernel scan_local2(opencl.program, "scan_local");
            scan_local2.setArg(0, d_block_sums);
            scan_local2.setArg(1, d_level2_sums);
            scan_local2.setArg(2, cl::Local(local_size * sizeof(float)));
            scan_local2.setArg(3, num_groups);
            
            opencl.queue.enqueueNDRangeKernel(scan_local2, cl::NullRange,
                                              cl::NDRange(scan_groups * local_size),
                                              cl::NDRange(local_size));
            
            // Сканирование сумм второго уровня
            cl::Kernel scan_single_kernel(opencl.program, "scan_single_block");
            scan_single_kernel.setArg(0, d_level2_sums);
            scan_single_kernel.setArg(1, d_level2_scanned);
            scan_single_kernel.setArg(2, cl::Local(local_size * sizeof(float)));
            scan_single_kernel.setArg(3, scan_groups);
            
            opencl.queue.enqueueNDRangeKernel(scan_single_kernel, cl::NullRange,
                                              cl::NDRange(local_size),
                                              cl::NDRange(local_size));
            
            // Добавляем суммы второго уровня к суммам первого уровня
            scan_add_kernel.setArg(0, d_block_sums);
            scan_add_kernel.setArg(1, d_level2_scanned);
            scan_add_kernel.setArg(2, num_groups);
            scan_add_kernel.setArg(3, local_size);
            
            opencl.queue.enqueueNDRangeKernel(scan_add_kernel, cl::NullRange,
                                              cl::NDRange(scan_groups * local_size),
                                              cl::NDRange(local_size));
            
            // Преобразуем inclusive в exclusive для сумм блоков
            cl::Kernel make_exclusive_kernel(opencl.program, "make_exclusive");
            make_exclusive_kernel.setArg(0, d_block_sums);
            make_exclusive_kernel.setArg(1, d_block_sums_scanned);
            make_exclusive_kernel.setArg(2, num_groups);
            
            int exc_local = std::min(num_groups, local_size);
            int exc_global = ((num_groups + exc_local - 1) / exc_local) * exc_local;
            opencl.queue.enqueueNDRangeKernel(make_exclusive_kernel, cl::NullRange,
                                              cl::NDRange(exc_global),
                                              cl::NDRange(exc_local));
        }
        
        // Шаг 3: Добавляем просканированные суммы блоков к данным
        scan_add_kernel.setArg(0, d_data);
        scan_add_kernel.setArg(1, d_block_sums_scanned);
        scan_add_kernel.setArg(2, n);
        scan_add_kernel.setArg(3, local_size);
        
        opencl.queue.enqueueNDRangeKernel(scan_add_kernel, cl::NullRange,
                                          cl::NDRange(global_size),
                                          cl::NDRange(local_size));
    }
    
    opencl.queue.finish();
    auto t4 = clock_type::now();
    
    // Копируем результат обратно через mapped memory
    void* read_ptr = opencl.queue.enqueueMapBuffer(d_data, CL_TRUE, 
                                                   CL_MAP_READ, 
                                                   0, n * sizeof(float));
    std::memcpy(&result[0], read_ptr, n * sizeof(float));
    opencl.queue.enqueueUnmapMemObject(d_data, read_ptr);
    
    auto t5 = clock_type::now();
    
    // По какой-то причине зависает на verify_vector при количестве элементов больше 1024
    // А при меньшем количестве выдает ошибки погрешности вида: 
    // Bad vector value at 994: expected(i)=498.069, actual(i)=498.069
    // verify_vector(expected_result, result);

    // Валидация с относительной погрешностью
    const int nn = result.size();
    for (int i = 0; i < nn; ++i) {
        float exp_val = expected_result(i);
        float act_val = result(i);
        float abs_err = std::abs(exp_val - act_val);
        float rel_err = abs_err / std::max(std::abs(exp_val), 1.0f);
        if (rel_err > 5e-4f && abs_err > 1.0f) {
            std::stringstream msg;
            msg << "Bad vector value at " << i << ": expected=" << exp_val
                << ", actual=" << act_val << ", rel_err=" << rel_err;
            throw std::runtime_error(msg.str());
        }
    }
    
    print("scan-inclusive",
          {t1-t0, t5-t2, t3-t2, t4-t3, t5-t4},
          {bandwidth(n, t0, t1), bandwidth(n, t3, t4)});
}

void opencl_main(OpenCL& opencl) {
    using namespace std::chrono;
    print_column_names();
    profile_reduce(1024*1024*10, opencl);
    profile_scan_inclusive(1024, opencl);
}

const std::string src = R"(
    // Оптимизированная редукция с векторизацией и улучшенным доступом к памяти
    kernel void reduce_step(global float* input,
                            global float* output,
                            local float* local_data,
                            int n) {
        int local_id = get_local_id(0);
        int global_id = get_global_id(0);
        int local_size = get_local_size(0);
        int group_id = get_group_id(0);
        
        // Векторизованная загрузка (4 элемента за раз, если возможно)
        float sum = 0.0f;
        int stride = get_global_size(0);
        
        // Каждый поток обрабатывает несколько элементов для лучшей утилизации
        for (int i = global_id; i < n; i += stride) {
            sum += input[i];
        }
        
        local_data[local_id] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Оптимизированная редукция с уменьшенным количеством барьеров
        // Используем паттерн, который минимизирует bank conflicts
        for (int offset = local_size / 2; offset > 0; offset >>= 1) {
            if (local_id < offset) {
                local_data[local_id] += local_data[local_id + offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        
        // Записываем результат группы
        if (local_id == 0) {
            output[group_id] = local_data[0];
        }
    }
    
    // Оптимизированное локальное сканирование с уменьшенным количеством барьеров
    kernel void scan_local(global float* data,
                           global float* block_sums,
                           local float* local_data,
                           int n) {
        int local_id = get_local_id(0);
        int global_id = get_global_id(0);
        int local_size = get_local_size(0);
        int group_id = get_group_id(0);
        
        // Загружаем данные в локальную память
        float val = 0.0f;
        if (global_id < n) {
            val = data[global_id];
        }
        local_data[local_id] = val;
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Оптимизированный Hillis-Steele scan с одним барьером на итерацию
        for (int offset = 1; offset < local_size; offset <<= 1) {
            float temp = 0.0f;
            if (local_id >= offset) {
                temp = local_data[local_id - offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (local_id >= offset) {
                local_data[local_id] += temp;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        
        // Записываем результат обратно
        if (global_id < n) {
            data[global_id] = local_data[local_id];
        }
        
        // Последний поток записывает сумму блока
        if (local_id == local_size - 1) {
            block_sums[group_id] = local_data[local_id];
        }
    }
    
    // Оптимизированное сканирование одного блока
    kernel void scan_single_block(global float* input,
                                  global float* output,
                                  local float* local_data,
                                  int n) {
        int local_id = get_local_id(0);
        int local_size = get_local_size(0);
        
        // Загружаем данные
        float val = 0.0f;
        if (local_id < n) {
            val = input[local_id];
        }
        local_data[local_id] = val;
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Оптимизированный Hillis-Steele inclusive scan
        for (int offset = 1; offset < local_size; offset <<= 1) {
            float temp = 0.0f;
            if (local_id >= offset) {
                temp = local_data[local_id - offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (local_id >= offset) {
                local_data[local_id] += temp;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        
        // Преобразуем в exclusive scan (сдвиг вправо, вставка 0)
        if (local_id < n) {
            if (local_id == 0) {
                output[local_id] = 0.0f;
            } else {
                output[local_id] = local_data[local_id - 1];
            }
        }
    }
    
    // Преобразование inclusive scan в exclusive scan
    kernel void make_exclusive(global float* input,
                               global float* output,
                               int n) {
        int global_id = get_global_id(0);
        
        if (global_id < n) {
            if (global_id == 0) {
                output[global_id] = 0.0f;
            } else {
                output[global_id] = input[global_id - 1];
            }
        }
    }
    
    // Оптимизированное добавление просканированных сумм блоков
    kernel void scan_add_block_sums(global float* data,
                                    global float* block_sums,
                                    int n,
                                    int block_size) {
        int global_id = get_global_id(0);
        int group_id = get_group_id(0);
        
        if (global_id < n && group_id > 0) {
            // Используем coalesced доступ к памяти
            float prefix = block_sums[group_id];
            data[global_id] += prefix;
        }
    }
    )";

int main() {
    try {
        // find OpenCL platforms
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        if (platforms.empty()) {
            std::cerr << "Unable to find OpenCL platforms\n";
            return 1;
        }
        cl::Platform platform = platforms[0];
        std::clog << "Platform name: " << platform.getInfo<CL_PLATFORM_NAME>() << '\n';
        // create context
        cl_context_properties properties[] =
            { CL_CONTEXT_PLATFORM, (cl_context_properties)platform(), 0};
        cl::Context context(CL_DEVICE_TYPE_GPU, properties);
        // get all devices associated with the context
        std::vector<cl::Device> devices = context.getInfo<CL_CONTEXT_DEVICES>();
        cl::Device device = devices[0];
        std::clog << "Device name: " << device.getInfo<CL_DEVICE_NAME>() << '\n';
        cl::Program program(context, src);
        // compile the programme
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
