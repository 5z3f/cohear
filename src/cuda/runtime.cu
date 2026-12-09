#include "cuda/cuda.h"
#include "cuda/common.cuh"

#include <cstdint>
#include <cstdio>

namespace cohear::cuda
{
    namespace
    {
        struct state
        {
            cudaStream_t stream = nullptr;
            int device = -1;
            int sms = 1;
            std::string error;
            std::size_t in_use = 0;
            std::size_t peak = 0;
            // what the device had free at init, less a margin: past it Windows would page device memory to the
            // host and every kernel would crawl, so allocations fail instead
            std::size_t budget = SIZE_MAX;
        };

        state &global() noexcept
        {
            static state s;
            return s;
        }
    }

    cudaStream_t stream() noexcept
    {
        return global().stream;
    }

    int sm_count() noexcept
    {
        return global().sms;
    }

    bool check(cudaError_t status, const char *what) noexcept
    {
        if (status == cudaSuccess)
            return true;
        state &s = global();
        if (s.error.empty())
            s.error = std::string(what) + ": " + cudaGetErrorString(status);
        return false;
    }

    void check_launch(const char *kernel) noexcept
    {
        check(cudaGetLastError(), kernel);
    }

    bool init(int device)
    {
        state &s = global();
        if (s.stream != nullptr)
            return s.error.empty();
        if (!driver_present())
        {
            s.error = "no NVIDIA driver";
            return false;
        }
        int count = 0;
        if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount"))
            return false;
        if (device < 0 || device >= count)
        {
            s.error = count == 0 ? "no CUDA device" : "no CUDA device " + std::to_string(device);
            return false;
        }
        if (!check(cudaSetDevice(device), "cudaSetDevice"))
            return false;
        if (!check(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "cudaStreamCreate"))
            return false;
        s.device = device;
        check(cudaDeviceGetAttribute(&s.sms, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
        std::size_t free = 0;
        std::size_t total = 0;
        if (check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo"))
        {
            constexpr std::size_t margin = 128ull << 20;
            s.budget = free > margin ? free - margin : 0;
        }
        return true;
    }

    std::string device_description()
    {
        cudaDeviceProp p{};
        if (global().device < 0 || cudaGetDeviceProperties(&p, global().device) != cudaSuccess)
            return "no device";
        char text[320];
        std::snprintf(text, sizeof text, "%s, compute %d.%d, %.1f GB", p.name, p.major, p.minor,
            static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
        return text;
    }

    bool synchronize()
    {
        if (global().stream != nullptr)
            check(cudaStreamSynchronize(global().stream), "cudaStreamSynchronize");
        return global().error.empty();
    }

    const std::string &error() noexcept
    {
        return global().error;
    }

    std::size_t memory_in_use() noexcept
    {
        return global().in_use;
    }

    std::size_t peak_memory() noexcept
    {
        return global().peak;
    }

    bool recover()
    {
        state &s = global();
        if (s.stream == nullptr || s.error.empty())
            return true;
        if (cudaPeekAtLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
            return false;
        s.error.clear();
        return true;
    }

    void reset_peak() noexcept
    {
        global().peak = global().in_use;
    }

    buffer::~buffer()
    {
        release();
    }

    buffer::buffer(buffer &&other) noexcept : data_(other.data_), bytes_(other.bytes_)
    {
        other.data_ = nullptr;
        other.bytes_ = 0;
    }

    buffer &buffer::operator=(buffer &&other) noexcept
    {
        if (this != &other)
        {
            release();
            data_ = other.data_;
            bytes_ = other.bytes_;
            other.data_ = nullptr;
            other.bytes_ = 0;
        }
        return *this;
    }

    bool buffer::reserve(std::size_t bytes)
    {
        if (bytes <= bytes_ && data_ != nullptr)
            return true;
        release();
        if (bytes == 0)
            return true;
        state &g = global();
        if (g.in_use + bytes > g.budget)
        {
            if (g.error.empty())
            {
                char text[200];
                std::snprintf(text, sizeof text,
                    "not enough GPU memory: %.0f MB more on top of %.0f MB, %.0f MB free when loading started",
                    static_cast<double>(bytes) / 1048576.0, static_cast<double>(g.in_use) / 1048576.0,
                    static_cast<double>(g.budget) / 1048576.0);
                g.error = text;
            }
            return false;
        }
        // cudaFree inside release() waits for queued work that may still read the old allocation
        if (!check(cudaMalloc(&data_, bytes), "cudaMalloc"))
        {
            data_ = nullptr;
            return false;
        }
        bytes_ = bytes;
        state &s = global();
        s.in_use += bytes;
        s.peak = s.in_use > s.peak ? s.in_use : s.peak;
        return true;
    }

    void buffer::release() noexcept
    {
        if (data_ == nullptr)
            return;
        check(cudaFree(data_), "cudaFree");
        global().in_use -= bytes_;
        data_ = nullptr;
        bytes_ = 0;
    }

    graph::~graph()
    {
        clear();
    }

    bool graph::record()
    {
        clear();
        return check(cudaStreamBeginCapture(stream(), cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    }

    bool graph::stop_recording()
    {
        cudaGraph_t g = nullptr;
        if (!check(cudaStreamEndCapture(stream(), &g), "cudaStreamEndCapture"))
            return false;
        graph_ = g;
        cudaGraphExec_t e = nullptr;
        if (!check(cudaGraphInstantiate(&e, g, 0), "cudaGraphInstantiate"))
            return false;
        exec_ = e;
        return true;
    }

    bool graph::replay()
    {
        return exec_ != nullptr && check(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec_), stream()), "cudaGraphLaunch");
    }

    void graph::clear() noexcept
    {
        if (exec_ != nullptr)
            check(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec_)), "cudaGraphExecDestroy");
        if (graph_ != nullptr)
            check(cudaGraphDestroy(static_cast<cudaGraph_t>(graph_)), "cudaGraphDestroy");
        exec_ = nullptr;
        graph_ = nullptr;
    }

    bool upload(buffer &dst, const void *src, std::size_t bytes)
    {
        if (!dst.reserve(bytes))
            return false;
        upload_to(dst.as<void>(), src, bytes);
        return global().error.empty();
    }

    void upload_to(void *dst, const void *src, std::size_t bytes)
    {
        if (bytes == 0)
            return;
        // pageable host memory: the copy is staged before this returns, so the source may change afterwards
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream()), "upload");
    }

    bool download(void *dst, const void *src, std::size_t bytes)
    {
        if (bytes != 0)
            check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream()), "download");
        return synchronize();
    }

    void copy_rows(void *dst, std::size_t dst_pitch, const void *src, std::size_t src_pitch, std::size_t width,
        std::size_t rows)
    {
        if (width == 0 || rows == 0)
            return;
        check(cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, rows, cudaMemcpyDeviceToDevice, stream()),
            "copy_rows");
    }
}
