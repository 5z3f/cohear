#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest.h>

#ifdef _WIN32
#include <windows.h>
#endif

int main(int argc, char **argv)
{
#ifdef _WIN32
    // transcripts in failure messages are UTF-8
    SetConsoleOutputCP(CP_UTF8);
#endif
    return doctest::Context(argc, argv).run();
}
