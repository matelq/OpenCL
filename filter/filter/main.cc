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
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

#include "filter.hh"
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

void print(const char* name, std::array<duration,5> dt) {
    using namespace std::chrono;
    std::cout << std::setw(19) << name;
    for (size_t i=0; i<5; ++i) {
        std::stringstream tmp;
        tmp << duration_cast<microseconds>(dt[i]).count() << "us";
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
    std::cout << '\n';
}

struct OpenCL {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::Program program;
    cl::CommandQueue queue;
};

void profile_filter(int n, OpenCL& opencl) {
    auto input = random_std_vector<float>(n);
    std::vector<float> result, expected_result;
    expected_result.reserve(n);
    
    auto t0 = clock_type::now();
    filter(input, expected_result, [] (float x) { return x > 0; });
    auto t1 = clock_type::now();
    
    const int local_size = 256;
    int num_groups = (n + local_size - 1) / local_size;
    int global_size = num_groups * local_size;
    cl::Buffer d_input(opencl.context, 
                       CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                       n * sizeof(float));
    cl::Buffer d_predicate(opencl.context, CL_MEM_READ_WRITE, n * sizeof(int));
    cl::Buffer d_indices(opencl.context, CL_MEM_READ_WRITE, n * sizeof(int));
    cl::Buffer d_block_sums(opencl.context, CL_MEM_READ_WRITE, num_groups * sizeof(int));
    cl::Buffer d_block_sums_scanned(opencl.context, CL_MEM_READ_WRITE, num_groups * sizeof(int));
    cl::Buffer d_output(opencl.context, CL_MEM_READ_WRITE | CL_MEM_HOST_READ_ONLY, n * sizeof(float));
    
    void* mapped_ptr = opencl.queue.enqueueMapBuffer(d_input, CL_TRUE, 
                                                      CL_MAP_WRITE_INVALIDATE_REGION, 
                                                      0, n * sizeof(float));
    std::memcpy(mapped_ptr, input.data(), n * sizeof(float));
    opencl.queue.flush();
    auto t2 = clock_type::now();
    
    opencl.queue.enqueueUnmapMemObject(d_input, mapped_ptr);
    auto t3 = clock_type::now();
    
    // Шаг 1: Создание предикатного массива (1 если x>0, иначе 0)
    cl::Kernel predicate_kernel(opencl.program, "create_predicate");
    predicate_kernel.setArg(0, d_input);
    predicate_kernel.setArg(1, d_predicate);
    predicate_kernel.setArg(2, n);
    
    opencl.queue.enqueueNDRangeKernel(predicate_kernel, cl::NullRange,
                                      cl::NDRange(global_size),
                                      cl::NDRange(local_size));
    
    // Шаг 2: Эксклюзивный scan предикатного массива для получения индексов вывода
    // Используется иерархический scan (только GPU, без синхронизации с CPU)
    cl::Kernel scan_local_kernel(opencl.program, "scan_local_exclusive");
    cl::Kernel scan_add_kernel(opencl.program, "scan_add_block_sums");
    scan_local_kernel.setArg(0, d_predicate);
    scan_local_kernel.setArg(1, d_indices);
    scan_local_kernel.setArg(2, d_block_sums);
    scan_local_kernel.setArg(3, cl::Local(local_size * sizeof(int)));
    scan_local_kernel.setArg(4, n);
    
    opencl.queue.enqueueNDRangeKernel(scan_local_kernel, cl::NullRange,
                                      cl::NDRange(global_size),
                                      cl::NDRange(local_size));
    
    // Сканирование сумм блоков (иерархическое, только GPU)
    if (num_groups > 1) {
        if (num_groups <= local_size) {
            cl::Kernel scan_single_kernel(opencl.program, "scan_single_block_exclusive");
            scan_single_kernel.setArg(0, d_block_sums);
            scan_single_kernel.setArg(1, d_block_sums_scanned);
            scan_single_kernel.setArg(2, cl::Local(local_size * sizeof(int)));
            scan_single_kernel.setArg(3, num_groups);
            
            opencl.queue.enqueueNDRangeKernel(scan_single_kernel, cl::NullRange,
                                              cl::NDRange(local_size),
                                              cl::NDRange(local_size));
        } else {
            // Многоуровневое иерархическое сканирование (рекурсия только на GPU)
            int scan_groups = (num_groups + local_size - 1) / local_size;
            cl::Buffer d_level2_sums(opencl.context, CL_MEM_READ_WRITE, scan_groups * sizeof(int));
            cl::Buffer d_level2_scanned(opencl.context, CL_MEM_READ_WRITE, scan_groups * sizeof(int));
            
            cl::Kernel scan_local2(opencl.program, "scan_local_inclusive");
            scan_local2.setArg(0, d_block_sums);
            scan_local2.setArg(1, d_level2_sums);
            scan_local2.setArg(2, cl::Local(local_size * sizeof(int)));
            scan_local2.setArg(3, num_groups);
            
            opencl.queue.enqueueNDRangeKernel(scan_local2, cl::NullRange,
                                              cl::NDRange(scan_groups * local_size),
                                              cl::NDRange(local_size));
            
            cl::Kernel scan_single_kernel(opencl.program, "scan_single_block_exclusive");
            scan_single_kernel.setArg(0, d_level2_sums);
            scan_single_kernel.setArg(1, d_level2_scanned);
            scan_single_kernel.setArg(2, cl::Local(local_size * sizeof(int)));
            scan_single_kernel.setArg(3, scan_groups);
            
            opencl.queue.enqueueNDRangeKernel(scan_single_kernel, cl::NullRange,
                                              cl::NDRange(local_size),
                                              cl::NDRange(local_size));
            
            scan_add_kernel.setArg(0, d_block_sums);
            scan_add_kernel.setArg(1, d_level2_scanned);
            scan_add_kernel.setArg(2, num_groups);
            scan_add_kernel.setArg(3, local_size);
            
            int add_local = std::min(num_groups, local_size);
            int add_global = ((num_groups + add_local - 1) / add_local) * add_local;
            opencl.queue.enqueueNDRangeKernel(scan_add_kernel, cl::NullRange,
                                              cl::NDRange(add_global),
                                              cl::NDRange(add_local));
            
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
        
        scan_add_kernel.setArg(0, d_indices);
        scan_add_kernel.setArg(1, d_block_sums_scanned);
        scan_add_kernel.setArg(2, n);
        scan_add_kernel.setArg(3, local_size);
        
        opencl.queue.enqueueNDRangeKernel(scan_add_kernel, cl::NullRange,
                                          cl::NDRange(global_size),
                                          cl::NDRange(local_size));
    }
    
    cl::Kernel init_kernel(opencl.program, "init_zero");
    init_kernel.setArg(0, d_output);
    init_kernel.setArg(1, n);
    opencl.queue.enqueueNDRangeKernel(init_kernel, cl::NullRange,
                                      cl::NDRange(global_size),
                                      cl::NDRange(local_size));
    
    // Шаг 3: Рассеивание элементов в выходной массив по индексам
    cl::Kernel scatter_kernel(opencl.program, "scatter_positive");
    scatter_kernel.setArg(0, d_input);
    scatter_kernel.setArg(1, d_predicate);
    scatter_kernel.setArg(2, d_indices);
    scatter_kernel.setArg(3, d_output);
    scatter_kernel.setArg(4, n);
    
    opencl.queue.enqueueNDRangeKernel(scatter_kernel, cl::NullRange,
                                      cl::NDRange(global_size),
                                      cl::NDRange(local_size));
    
    // Вычисление размера вывода через редукцию
    cl::Kernel get_size_kernel(opencl.program, "get_output_size");
    get_size_kernel.setArg(0, d_predicate);
    get_size_kernel.setArg(1, d_block_sums);
    get_size_kernel.setArg(2, cl::Local(local_size * sizeof(int)));
    get_size_kernel.setArg(3, n);
    
    opencl.queue.enqueueNDRangeKernel(get_size_kernel, cl::NullRange,
                                      cl::NDRange(global_size),
                                      cl::NDRange(local_size));
    
    // Рекурсивная редукция сумм блоков для получения итогового размера (только GPU)
    int current_n = num_groups;
    cl::Buffer* size_input = &d_block_sums;
    cl::Buffer* size_output = &d_block_sums_scanned;
    
    while (current_n > 1) {
        int size_groups = (current_n + local_size - 1) / local_size;
        int size_global = size_groups * local_size;
        
        cl::Kernel reduce_size_kernel(opencl.program, "reduce_size_step");
        reduce_size_kernel.setArg(0, *size_input);
        reduce_size_kernel.setArg(1, *size_output);
        reduce_size_kernel.setArg(2, cl::Local(local_size * sizeof(int)));
        reduce_size_kernel.setArg(3, current_n);
        
        opencl.queue.enqueueNDRangeKernel(reduce_size_kernel, cl::NullRange,
                                          cl::NDRange(size_global),
                                          cl::NDRange(local_size));
        
        current_n = size_groups;
        std::swap(size_input, size_output);
    }
    
    opencl.queue.finish();
    auto t4 = clock_type::now();
    
    int output_size = 0;
    opencl.queue.enqueueReadBuffer(*size_input, CL_TRUE, 0, sizeof(int), &output_size);
    
    result.resize(output_size);
    if (output_size > 0) {
        void* read_ptr = opencl.queue.enqueueMapBuffer(d_output, CL_TRUE, 
                                                       CL_MAP_READ, 
                                                       0, output_size * sizeof(float));
        std::memcpy(result.data(), read_ptr, output_size * sizeof(float));
        opencl.queue.enqueueUnmapMemObject(d_output, read_ptr);
    }
    
    auto t5 = clock_type::now();
    
    verify_vector(expected_result, result);
    
    print("filter",
          {t1-t0, t5-t2, t3-t2, t4-t3, t5-t4});
}

void opencl_main(OpenCL& opencl) {
    using namespace std::chrono;
    print_column_names();
    profile_filter(1024*1024, opencl);
}

const std::string src = R"(
    kernel void init_zero(global float* data, int n) {
        int global_id = get_global_id(0);
        if (global_id < n) {
            data[global_id] = 0.0f;
        }
    }
    
    // Шаг 1: Создание предикатного массива (1 если x>0, иначе 0)
    kernel void create_predicate(global float* input,
                                 global int* predicate,
                                 int n) {
        int global_id = get_global_id(0);
        if (global_id < n) {
            predicate[global_id] = (input[global_id] > 0.0f) ? 1 : 0;
        }
    }
    
    // Эксклюзивный scan с оптимизацией локальной памяти
    kernel void scan_local_exclusive(global int* input,
                                     global int* output,
                                     global int* block_sums,
                                     local int* local_data,
                                     int n) {
        int local_id = get_local_id(0);
        int global_id = get_global_id(0);
        int local_size = get_local_size(0);
        int group_id = get_group_id(0);
        
        int val = 0;
        if (global_id < n) {
            val = input[global_id];
        }
        local_data[local_id] = val;
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Hillis-Steele inclusive scan
        for (int offset = 1; offset < local_size; offset <<= 1) {
            int temp = 0;
            if (local_id >= offset) {
                temp = local_data[local_id - offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (local_id >= offset) {
                local_data[local_id] += temp;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        
        int exclusive_sum = 0;
        if (local_id > 0) {
            exclusive_sum = local_data[local_id - 1];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        
        if (global_id < n) {
            output[global_id] = exclusive_sum;
        }
        
        if (local_id == local_size - 1) {
            block_sums[group_id] = local_data[local_id];
        }
    }
    
    kernel void scan_single_block_exclusive(global int* input,
                                            global int* output,
                                            local int* local_data,
                                            int n) {
        int local_id = get_local_id(0);
        int local_size = get_local_size(0);
        
        int val = 0;
        if (local_id < n) {
            val = input[local_id];
        }
        local_data[local_id] = val;
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Hillis-Steele inclusive scan
        for (int offset = 1; offset < local_size; offset <<= 1) {
            int temp = 0;
            if (local_id >= offset) {
                temp = local_data[local_id - offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (local_id >= offset) {
                local_data[local_id] += temp;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        
        if (local_id < n) {
            if (local_id == 0) {
                output[local_id] = 0;
            } else {
                output[local_id] = local_data[local_id - 1];
            }
        }
    }
    
    kernel void scan_local_inclusive(global int* data,
                                     global int* block_sums,
                                     local int* local_data,
                                     int n) {
        int local_id = get_local_id(0);
        int global_id = get_global_id(0);
        int local_size = get_local_size(0);
        int group_id = get_group_id(0);
        
        int val = 0;
        if (global_id < n) {
            val = data[global_id];
        }
        local_data[local_id] = val;
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Hillis-Steele inclusive scan
        for (int offset = 1; offset < local_size; offset <<= 1) {
            int temp = 0;
            if (local_id >= offset) {
                temp = local_data[local_id - offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (local_id >= offset) {
                local_data[local_id] += temp;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        
        if (global_id < n) {
            data[global_id] = local_data[local_id];
        }
        
        if (local_id == local_size - 1) {
            block_sums[group_id] = local_data[local_id];
        }
    }
    
    kernel void make_exclusive(global int* input,
                               global int* output,
                               int n) {
        int global_id = get_global_id(0);
        if (global_id < n) {
            if (global_id == 0) {
                output[global_id] = 0;
            } else {
                output[global_id] = input[global_id - 1];
            }
        }
    }
    
    kernel void scan_add_block_sums(global int* data,
                                    global int* block_sums,
                                    int n,
                                    int block_size) {
        int global_id = get_global_id(0);
        int group_id = get_group_id(0);
        
        if (global_id < n && group_id > 0) {
            data[global_id] += block_sums[group_id];
        }
    }
    
    // Шаг 3: Рассеивание положительных элементов в выходной массив
    kernel void scatter_positive(global float* input,
                                 global int* predicate,
                                 global int* indices,
                                 global float* output,
                                 int n) {
        int global_id = get_global_id(0);
        if (global_id < n) {
            if (predicate[global_id] == 1) {
                int output_index = indices[global_id];
                if (output_index >= 0) {
                    output[output_index] = input[global_id];
                }
            }
        }
    }
    
    // Вычисление размера вывода через редукцию
    kernel void get_output_size(global int* predicate,
                                global int* block_sums,
                                local int* local_data,
                                int n) {
        int global_id = get_global_id(0);
        int local_id = get_local_id(0);
        int local_size = get_local_size(0);
        int group_id = get_group_id(0);
        
        int val = 0;
        if (global_id < n) {
            val = predicate[global_id];
        }
        local_data[local_id] = val;
        barrier(CLK_LOCAL_MEM_FENCE);
        
        for (int offset = local_size / 2; offset > 0; offset >>= 1) {
            if (local_id < offset) {
                local_data[local_id] += local_data[local_id + offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        
        if (local_id == 0) {
            block_sums[group_id] = local_data[0];
        }
    }
    
    kernel void reduce_size_step(global int* input,
                                 global int* output,
                                 local int* local_data,
                                 int n) {
        int local_id = get_local_id(0);
        int global_id = get_global_id(0);
        int local_size = get_local_size(0);
        int group_id = get_group_id(0);
        
        int sum = 0;
        int stride = get_global_size(0);
        
        for (int i = global_id; i < n; i += stride) {
            sum += input[i];
        }
        
        local_data[local_id] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        
        for (int offset = local_size / 2; offset > 0; offset >>= 1) {
            if (local_id < offset) {
                local_data[local_id] += local_data[local_id + offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        
        if (local_id == 0) {
            output[group_id] = local_data[0];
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
