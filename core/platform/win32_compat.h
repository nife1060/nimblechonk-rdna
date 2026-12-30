// Native Windows platform prologue (force-included on _WIN32 in place of Linux crt_compat.h).
// Bypasses core/platform/{windows,psapi,shellapi,bcrypt}.h so real Windows SDK headers are used.
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <process.h>

#ifndef strcasecmp
#define strcasecmp _stricmp
#endif
#ifndef strncasecmp
#define strncasecmp _strnicmp
#endif
#ifndef F_OK
#define F_OK 0
#endif
#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#endif
#ifndef WIFEXITED
#define WIFEXITED(s) (1)
#endif
#ifndef WEXITSTATUS
#define WEXITSTATUS(s) (s)
#endif

using ssize_t = long long;

static inline int mkdir(const char* path, int /*mode*/) { return _mkdir(path); }
static inline int unlink(const char* path) { return _unlink(path); }
static inline int access(const char* path, int mode) { return _access(path, mode); }
static inline int getpid() { return _getpid(); }
static inline int isatty(int fd) { return _isatty(fd); }
static inline FILE* popen(const char* cmd, const char* mode) { return _popen(cmd, mode); }
static inline int pclose(FILE* f) { return _pclose(f); }
static inline int fseeko(FILE* f, long long off, int origin) { return _fseeki64(f, off, origin); }
static inline long long ftello(FILE* f) { return _ftelli64(f); }
#ifdef __cplusplus
#include <thread>
static inline int sched_yield() { std::this_thread::yield(); return 0; }
#endif

static inline struct tm* gmtime_r(const time_t* t, struct tm* out) {
    return (gmtime_s(out, t) == 0) ? out : nullptr;
}
static inline struct tm* localtime_r(const time_t* t, struct tm* out) {
    return (localtime_s(out, t) == 0) ? out : nullptr;
}
static inline int setenv(const char* name, const char* value, int overwrite) {
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value ? value : "");
}
#endif

// Cross-platform helpers implemented natively in core/platform/win32_platform.cpp
void nc_platform_unpin_thread();
void nc_platform_set_rt_io_thread(bool enable);
int nc_platform_physical_cores();
double nc_platform_mem_available_gib();
double nc_platform_loadavg_1m();
