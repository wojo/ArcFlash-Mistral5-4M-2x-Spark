#pragma once
// Borrow GB10 display carveout from spark-attic's atticd (protocol of spark_attic 0.1.9) as one CUDA range.
// NC_SPARK_ATTIC=1 turns it on. SPARK_ATTIC_SOCK and SPARK_ATTIC_KEY_FILE as in the Python client. The key is never printed.
#include <cuda.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace nc {

class AtticRange {
public:
    static constexpr size_t SLICE = 2ULL << 20;
    AtticRange() = default;
    AtticRange(const AtticRange&) = delete;
    AtticRange& operator=(const AtticRange&) = delete;
    ~AtticRange() { release(); }

    static bool requested() {
        const char* e = std::getenv("NC_SPARK_ATTIC");
        return e && std::atoi(e) != 0;
    }
    uint8_t* ptr() const { return reinterpret_cast<uint8_t*>(va_); }
    size_t   size() const { return size_; }

    // Borrow, map and zero nbytes (rounded up to 2 MiB). Waits up to wait_s for an earlier run's slices to drain.
    bool borrow(size_t nbytes, int device, int wait_s, std::string& err) {
        const size_t want = (nbytes + SLICE - 1) / SLICE * SLICE;
        std::string key;
        if (!read_key(key, err)) return false;
        for (int left = wait_s;; --left) {
            if (try_borrow(want, device, key, err)) return true;
            release();
            if (left <= 0) return false;
            sleep(1);
        }
    }

    void release() {
        if (mapped_) cuMemUnmap(va_, size_);
        if (va_)     cuMemAddressFree(va_, size_);
        if (handle_) cuMemRelease(handle_);
        if (sock_ >= 0) close(sock_);
        mapped_ = false; va_ = 0; handle_ = 0; sock_ = -1; size_ = 0;
    }

private:
    CUdeviceptr va_ = 0;
    CUmemGenericAllocationHandle handle_ = 0;
    size_t size_ = 0;
    int  sock_ = -1;
    bool mapped_ = false;

    static bool read_key(std::string& key, std::string& err) {
        const char* path = std::getenv("SPARK_ATTIC_KEY_FILE");
        if (!path || !*path) { err = "SPARK_ATTIC_KEY_FILE is not set"; return false; }
        FILE* f = std::fopen(path, "r");
        if (!f) { err = "cannot open the key file (root only?)"; return false; }
        char buf[256];
        const size_t n = std::fread(buf, 1, sizeof(buf), f);
        std::fclose(f);
        key.assign(buf, n);
        while (!key.empty() && std::strchr(" \t\r\n", key.back())) key.pop_back();
        bool ok = !key.empty() && key.size() <= 127;
        for (unsigned char c : key) ok = ok && c >= 0x21 && c <= 0x7E && c != '"' && c != '\\';
        if (!ok) err = "the key file has no usable key";
        return ok;
    }

    static bool cu_ok(CUresult rc, const char* what, std::string& err) {
        if (rc == CUDA_SUCCESS) return true;
        const char* name = nullptr;
        cuGetErrorName(rc, &name);
        err = std::string(what) + ": " + (name ? name : "unknown CUDA error");
        return false;
    }

    bool try_borrow(size_t want, int device, const std::string& key, std::string& err) {
        const char* path = std::getenv("SPARK_ATTIC_SOCK");
        if (!path || !*path) path = "/run/spark-attic/attic.sock";
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (std::strlen(path) >= sizeof(addr.sun_path)) { err = "socket path too long"; return false; }
        std::strcpy(addr.sun_path, path);
        sock_ = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (sock_ < 0) { err = "socket() failed"; return false; }
        timeval tv{5, 0};
        setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(sock_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            err = std::string("no atticd at ") + path + ": " + std::strerror(errno);
            return false;
        }
        const std::string req = "{\"key\":\"" + key + "\",\"op\":\"alloc\",\"size\":" + std::to_string(want) + "}";
        if (send(sock_, req.data(), req.size(), MSG_NOSIGNAL) != static_cast<ssize_t>(req.size())) {
            err = "atticd did not take the request"; return false;
        }
        char reply[4097] = {};
        alignas(cmsghdr) char ctl[CMSG_SPACE(sizeof(int) * 4)] = {};
        iovec iov{reply, 4096};
        msghdr msg{};
        msg.msg_iov = &iov; msg.msg_iovlen = 1; msg.msg_control = ctl; msg.msg_controllen = sizeof(ctl);
        const ssize_t n = recvmsg(sock_, &msg, MSG_CMSG_CLOEXEC);
        int fd = -1, nfds = 0;
        if (n >= 0) {
            for (cmsghdr* c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
                if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) continue;
                const int cnt = static_cast<int>((c->cmsg_len - CMSG_LEN(0)) / sizeof(int));
                for (int i = 0; i < cnt; ++i) {
                    int got; std::memcpy(&got, CMSG_DATA(c) + i * sizeof(int), sizeof(int));
                    if (nfds++ == 0) fd = got; else close(got);
                }
            }
        }
        const std::string text(reply, n > 0 ? static_cast<size_t>(n) : 0);
        const bool ok = n > 0 && !(msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) && nfds == 1 && json_true(text, "ok") &&
                        json_int(text, "size") == static_cast<long long>(want);
        if (!ok) {
            if (fd >= 0) close(fd);
            err = "atticd did not lend " + std::to_string(want >> 20) + " MiB: " + text.substr(0, 200);
            return false;
        }
        const bool imported = cu_ok(cuMemImportFromShareableHandle(&handle_, reinterpret_cast<void*>(static_cast<intptr_t>(fd)),
                                    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR), "cuMemImportFromShareableHandle", err);
        close(fd);
        if (!imported) { handle_ = 0; return false; }
        size_ = want;
        if (!cu_ok(cuMemAddressReserve(&va_, want, SLICE, 0, 0), "cuMemAddressReserve", err)) { va_ = 0; return false; }
        if (!cu_ok(cuMemMap(va_, want, 0, handle_, 0), "cuMemMap", err)) return false;
        mapped_ = true;
        CUmemAccessDesc acc{};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id   = device;
        acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        return cu_ok(cuMemSetAccess(va_, want, &acc, 1), "cuMemSetAccess", err) &&
               cu_ok(cuMemsetD8(va_, 0, want), "cuMemsetD8", err) &&   // a slice still holds its last user's bytes
               cu_ok(cuCtxSynchronize(), "cuCtxSynchronize", err);
    }

    static size_t value_at(const std::string& s, const char* k) {
        const size_t p = s.find(std::string("\"") + k + "\"");
        if (p == std::string::npos) return p;
        size_t q = s.find(':', p);
        if (q == std::string::npos) return q;
        return s.find_first_not_of(" \t", q + 1);
    }
    static bool json_true(const std::string& s, const char* k) {
        const size_t p = value_at(s, k);
        return p != std::string::npos && s.compare(p, 4, "true") == 0;
    }
    static long long json_int(const std::string& s, const char* k) {
        const size_t p = value_at(s, k);
        return p == std::string::npos ? -1 : std::atoll(s.c_str() + p);
    }
};

} // namespace nc
