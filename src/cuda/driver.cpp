#include "cuda/cuda.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cohear::cuda
{
    // the static CUDA runtime loads the driver on first use, and on a machine without one it can crash instead of
    // failing, so the driver's library is looked for first
    bool driver_present() noexcept
    {
#if defined(_WIN32)
        HMODULE library = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (library == nullptr)
            return false;
        FreeLibrary(library);
#else
        void *library = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (library == nullptr)
            return false;
        dlclose(library);
#endif
        return true;
    }
}
