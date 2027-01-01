// Modified for ArcFlash (2026), see NOTICE.
#include "af_knobs.h"
#include "af_line_reader.h"
#include "nc_config.h"
#include "nc_engine.h"
#include "nc_shm_ring.h"
#include "af_cpu.h"
#include "af_knobs.h"
#include "af_peer.h"
#include "nc_weights.h"
#include "af_log.h"
#include "af_op_ring.h" // Modified for ArcFlash (2026), see NOTICE.

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

nc::WeightQuantMode parse_quant(const std::string& s) {
    if (s == "bf16")     return nc::WeightQuantMode::BF16;
    if (s == "mxfp4")    return nc::WeightQuantMode::MXFP4;
    if (s == "int4_g32") return nc::WeightQuantMode::INT4_G32;
    if (s == "int4_g16") return nc::WeightQuantMode::INT4_G16;
    return nc::WeightQuantMode::MXFP8;
}

std::vector<int> parse_int_list(const std::string& csv) {
    std::vector<int> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

// Simple JSON field extractors for the Unix-socket IPC daemon protocol
std::string extract_json_str(const std::string& line, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return "";
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    p = line.find('"', p + 1);
    if (p == std::string::npos) return "";
    auto e = line.find('"', p + 1);
    if (e == std::string::npos) return "";
    return line.substr(p + 1, e - p - 1);
}

// Parse a JSON string value with full escape decoding (e.g. embedded JSON schema).
bool extract_json_escaped_str(const std::string& line, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return false;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    p = line.find('"', p + 1);
    if (p == std::string::npos) return false;
    size_t e = p + 1;
    while (e < line.size()) {
        if (line[e] == '\\') { e += 2; continue; }
        if (line[e] == '"') break;
        ++e;
    }
    if (e >= line.size()) return false;
    nc::JVal v;
    if (!nc::JParser::parse(std::string_view(line.data() + p, e - p + 1), v) || v.kind != nc::JVal::JStr) {
        return false;
    }
    out = std::move(v.s);
    return true;
}

double extract_json_num(const std::string& line, const std::string& key, double def) {
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return def;
    p = line.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    return std::strtod(line.c_str() + p + 1, nullptr);
}

std::vector<int> extract_json_int_array(const std::string& line, const std::string& key) {
    std::vector<int> out;
    std::string pat = "\"" + key + "\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return out;
    p = line.find('[', p + pat.size());
    if (p == std::string::npos) return out;
    auto e = line.find(']', p + 1);
    if (e == std::string::npos) return out;
    return parse_int_list(line.substr(p + 1, e - p - 1));
}

// The request's images, in order. False when one of them cannot be read: the prompt still holds its [IMG] tokens,
// and the next image's embeddings would shift into its span.
bool extract_json_images(const std::string& line, nc_shm_ring_t* shm_ring, std::vector<nc::ImageInput>& imgs) {
    std::string pat = "\"images\"";
    auto p = line.find(pat);
    if (p == std::string::npos) return true;
    p = line.find('[', p + pat.size());
    if (p == std::string::npos) return true;
    auto end = line.find(']', p + 1);
    if (end == std::string::npos) return true;
    std::string arr = line.substr(p + 1, end - p - 1);

    size_t pos = 0;
    while (pos < arr.size()) {
        auto ob = arr.find('{', pos);
        if (ob == std::string::npos) break;
        auto cb = arr.find('}', ob + 1);
        if (cb == std::string::npos) break;
        std::string obj = arr.substr(ob, cb - ob + 1);
        pos = cb + 1;

        int h = static_cast<int>(extract_json_num(obj, "height", 0));
        int w = static_cast<int>(extract_json_num(obj, "width", 0));
        int shm_slot = static_cast<int>(extract_json_num(obj, "shm_slot", -1));
        uint64_t shm_gen = static_cast<uint64_t>(extract_json_num(obj, "shm_gen", 0));
        std::string fpath = extract_json_str(obj, "path");
        if (h > 0 && w > 0 && shm_slot >= 0 && shm_ring != nullptr) {
            nc::ImageInput img;
            img.height = h;
            img.width  = w;
            size_t n_floats = static_cast<size_t>(3) * h * w;
            uint32_t byte_len = static_cast<uint32_t>(n_floats * sizeof(float));
            img.rgb_chw.resize(n_floats);
            if (nc_shm_ring_consume_copy(shm_ring, shm_slot, shm_gen,
                                         static_cast<uint32_t>(h), static_cast<uint32_t>(w),
                                         img.rgb_chw.data(), byte_len) == 0) {
                img.content_hash = img.ensure_hash();
                imgs.push_back(std::move(img));
                continue;
            }
        }
        if (h > 0 && w > 0 && !fpath.empty()) {
            nc::ImageInput img;
            img.height = h;
            img.width  = w;
            size_t n_floats = static_cast<size_t>(3) * h * w;
            img.rgb_chw.resize(n_floats);
            std::ifstream f(fpath, std::ios::binary);
            if (f.read(reinterpret_cast<char*>(img.rgb_chw.data()), n_floats * sizeof(float))) {
                img.content_hash = img.ensure_hash();
                imgs.push_back(std::move(img));
                continue;
            }
        }
        return false;
    }
    return true;
}

bool send_all(int fd, const std::string& s) {
    if (nc::af_peer_failed()) return false; // [AF:AF_PEER_WATCH] blocking writer (off by default): no results of a lost run
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

// Nonblocking full-close poll for the legacy writer. As with epoll, HUP/ERR
// distinguishes a gone peer from RDHUP-style UNIX write-half-close, which must
// remain eligible to receive the response.
bool socket_closed(int fd) {
    pollfd pfd{fd, 0, 0};
    int rc = 0;
    do {
        rc = poll(&pfd, 1, 0);
    } while (rc < 0 && errno == EINTR);
    return rc > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL));
}

// Round 7 Frontier 6: Nonblocking epoll Async IPC Writer!
// Decouples GPU continuous-batching scheduler from client socket backpressure/stalls:
//   - on_token() appends into bounded per-connection buffer (<0.5 us, zero blocking send()!)
//   - Dedicated epoll thread drains all sockets nonblockingly & detects disconnects immediately
//   - A stalled or dead client can NEVER stall unrelated GPU slots!
class AsyncIpcWriter {
public:
    static constexpr size_t MAX_QUEUE_BYTES = 4ULL * 1024 * 1024;

    struct Conn {
        int fd = -1;
        std::mutex mu;
        std::string buf;
        size_t off = 0;
        bool eof_after_flush = false;
        bool epollout_armed  = false;
        bool peer_write_closed = false;
        bool registered      = false;
        std::atomic<bool> dead{false};
    };

    AsyncIpcWriter() {
        ep_fd_   = epoll_create1(EPOLL_CLOEXEC);
        wake_fd_ = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (ep_fd_ >= 0 && wake_fd_ >= 0) {
            epoll_event ev{};
            ev.events  = EPOLLIN;
            ev.data.fd = wake_fd_;
            epoll_ctl(ep_fd_, EPOLL_CTL_ADD, wake_fd_, &ev);
            io_thread_ = std::thread([this]() { run_loop(); });
        }
    }

    ~AsyncIpcWriter() {
        stop_.store(true, std::memory_order_release);
        wake();
        if (io_thread_.joinable()) io_thread_.join();
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            for (auto& kv : conns_) {
                if (kv.second && kv.second->fd >= 0) close(kv.second->fd);
            }
            conns_.clear();
        }
        if (wake_fd_ >= 0) close(wake_fd_);
        if (ep_fd_ >= 0)   close(ep_fd_);
    }

    bool ok() const { return ep_fd_ >= 0 && wake_fd_ >= 0; }
    uint64_t hup_events() const { return hup_events_.load(std::memory_order_relaxed); }
    uint64_t err_events() const { return err_events_.load(std::memory_order_relaxed); }
    uint64_t rdhup_events() const { return rdhup_events_.load(std::memory_order_relaxed); }
    uint64_t dead_marked() const { return dead_marked_.load(std::memory_order_relaxed); }

    std::shared_ptr<Conn> register_conn(int fd) {
        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        auto c = std::make_shared<Conn>();
        c->fd = fd;
        c->buf.reserve(4096);
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            if (failed_) c->dead.store(true, std::memory_order_release); // [AF:AF_PEER_WATCH]
            conns_[fd] = c;
            pending_add_.push_back(c);
        }
        wake();
        return c;
    }

    // [AF:GRACEFUL_STOP] waits until every finished reply has left
    void af_flush(int ms) {
        for (int i = 0; i < ms / 10; ++i) {
            {
                std::lock_guard<std::mutex> lk(map_mu_);
                if (conns_.empty()) return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    // [/AF]

    bool enqueue(const std::shared_ptr<Conn>& c, const char* data, size_t len, bool is_eof) {
        if (!c || c->dead.load(std::memory_order_acquire)) return false;
        bool need_wake = false;
        int  fd;                               // [AF:AF_PEER_WATCH] read under c->mu: close_conn() writes it
        {
            std::lock_guard<std::mutex> lk(c->mu);
            if (c->dead.load(std::memory_order_relaxed)) return false;
            fd = c->fd;
            size_t queued = c->buf.size() - c->off;
            if (!is_eof && queued + len > MAX_QUEUE_BYTES) {
                c->dead.store(true, std::memory_order_release);
                need_wake = true;
            } else {
                bool was_idle = (queued == 0 && !c->eof_after_flush);
                if (c->off > 0 && c->off == c->buf.size()) {
                    c->buf.clear();
                    c->off = 0;
                }
                c->buf.append(data, len);
                if (is_eof) c->eof_after_flush = true;
                need_wake = was_idle || is_eof;
            }
        }
        if (need_wake) {
            {
                std::lock_guard<std::mutex> lk(map_mu_);
                dirty_fds_.push_back(fd);
            }
            wake();
        }
        return !c->dead.load(std::memory_order_acquire);
    }

    // [AF:AF_PEER_WATCH] The other rank is lost. Every open request gets one last line, and enqueue() refuses all further
    // tokens because the connection counts as dead: the GPU is about to produce meaningless ones. A finished answer that is
    // still in the buffer goes out as it is, because this process ends before the writer thread may get to it.
    void fail_all(const std::string& line) {
        std::vector<std::shared_ptr<Conn>> open;
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            failed_ = true;
            for (auto& kv : conns_) open.push_back(kv.second);
        }
        for (auto& c : open) {
            std::lock_guard<std::mutex> lk(c->mu);
            if (c->fd < 0 || c->dead.load(std::memory_order_acquire)) continue;
            if (!c->eof_after_flush) {
                c->dead.store(true, std::memory_order_release);
                c->buf.append(line);
            }
            while (c->off < c->buf.size()) {
                const ssize_t n = send(c->fd, c->buf.data() + c->off, c->buf.size() - c->off, MSG_NOSIGNAL | MSG_DONTWAIT);
                if (n <= 0) break;
                c->off += static_cast<size_t>(n);
            }
        }
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            for (auto& kv : conns_) dirty_fds_.push_back(kv.first); // the writer thread closes them, so clients stop waiting
        }
        wake();
    }
    // [/AF]

private:
    bool failed_ = false; // [AF:AF_PEER_WATCH] guarded by map_mu_

    void wake() {
        if (wake_fd_ >= 0) {
            uint64_t one = 1;
            ssize_t r = write(wake_fd_, &one, sizeof(one));
            (void)r;
        }
    }

    void close_conn(int fd, std::shared_ptr<Conn>& c) {
        {
            // Erase before close(): from then on accept() can give this fd number to a new connection, and an erase
            // after it would remove the new connection's entry, leaving its tokens unflushed and the request hung
            std::lock_guard<std::mutex> lk(map_mu_);
            auto it = conns_.find(fd);
            if (it != conns_.end() && it->second == c) conns_.erase(it);
        }
        if (c) {
            std::lock_guard<std::mutex> lk(c->mu); // [AF:AF_PEER_WATCH] fail_all() sends from another thread
            if (!c->dead.exchange(true, std::memory_order_release)) {
                dead_marked_.fetch_add(1, std::memory_order_relaxed);
            }
            if (c->registered) {
                epoll_ctl(ep_fd_, EPOLL_CTL_DEL, fd, nullptr);
                c->registered = false;
            }
            if (c->fd >= 0) {
                close(c->fd);
                c->fd = -1;
            }
        }
    }

    void flush_conn(int fd, std::shared_ptr<Conn>& c) {
        if (!c) return;
        std::unique_lock<std::mutex> lk(c->mu);
        if (c->dead.load(std::memory_order_relaxed)) {
            lk.unlock();
            close_conn(fd, c);
            return;
        }
        while (c->off < c->buf.size()) {
            ssize_t n = send(c->fd, c->buf.data() + c->off, c->buf.size() - c->off, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0) {
                c->off += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (!c->epollout_armed && c->registered) {
                    epoll_event ev{};
                    ev.events  = EPOLLOUT | EPOLLERR | EPOLLHUP;
                    if (!c->peer_write_closed) ev.events |= EPOLLRDHUP;
                    ev.data.fd = fd;
                    epoll_ctl(ep_fd_, EPOLL_CTL_MOD, fd, &ev);
                    c->epollout_armed = true;
                }
                return;
            }
            // Peer closed or fatal socket error
            lk.unlock();
            close_conn(fd, c);
            return;
        }
        // Buffer completely drained
        c->buf.clear();
        c->off = 0;
        if (c->eof_after_flush) {
            lk.unlock();
            close_conn(fd, c);
            return;
        }
        if (c->epollout_armed && c->registered) {
            epoll_event ev{};
            ev.events  = EPOLLERR | EPOLLHUP;
            if (!c->peer_write_closed) ev.events |= EPOLLRDHUP;
            ev.data.fd = fd;
            epoll_ctl(ep_fd_, EPOLL_CTL_MOD, fd, &ev);
            c->epollout_armed = false;
        }
    }

    void run_loop() {
        epoll_event events[64];
        while (!stop_.load(std::memory_order_acquire)) {
            int n = epoll_wait(ep_fd_, events, 64, 50);
            if (n < 0 && errno == EINTR) continue;

            // Drain wake_fd & process newly registered or dirty connections
            std::vector<std::shared_ptr<Conn>> adds;
            std::vector<int> dirties;
            {
                std::lock_guard<std::mutex> lk(map_mu_);
                adds.swap(pending_add_);
                dirties.swap(dirty_fds_);
            }
            for (auto& c : adds) {
                if (!c || c->fd < 0) continue;
                epoll_event ev{};
                ev.events  = EPOLLERR | EPOLLHUP | EPOLLRDHUP;
                ev.data.fd = c->fd;
                if (epoll_ctl(ep_fd_, EPOLL_CTL_ADD, c->fd, &ev) == 0) {
                    c->registered = true;
                }
                flush_conn(c->fd, c);
            }
            for (int fd : dirties) {
                std::shared_ptr<Conn> c;
                {
                    std::lock_guard<std::mutex> lk(map_mu_);
                    auto it = conns_.find(fd);
                    if (it != conns_.end()) c = it->second;
                }
                if (c) flush_conn(fd, c);
            }

            for (int i = 0; i < n; ++i) {
                int fd = events[i].data.fd;
                uint32_t evf = events[i].events;
                if (fd == wake_fd_) {
                    uint64_t val = 0;
                    while (read(wake_fd_, &val, sizeof(val)) > 0) {}
                    continue;
                }
                std::shared_ptr<Conn> c;
                {
                    std::lock_guard<std::mutex> lk(map_mu_);
                    auto it = conns_.find(fd);
                    if (it != conns_.end()) c = it->second;
                }
                // An unregistered entry is a new connection on a reused fd number, and the event is the closed one's
                if (!c || !c->registered) continue;
                // RDHUP is a normal UNIX write-half-close: the peer finished
                // sending but may still be reading our response. Only HUP/ERR
                // proves the whole connection is gone; output errors still
                // close through flush_conn().
                if (evf & EPOLLHUP) hup_events_.fetch_add(1, std::memory_order_relaxed);
                if (evf & EPOLLERR) err_events_.fetch_add(1, std::memory_order_relaxed);
                if (evf & (EPOLLERR | EPOLLHUP)) {
                    if ((evf & EPOLLRDHUP) && !c->peer_write_closed)
                        rdhup_events_.fetch_add(1, std::memory_order_relaxed);
                    close_conn(fd, c);
                    continue;
                }
                if ((evf & EPOLLRDHUP) && !c->peer_write_closed) {
                    rdhup_events_.fetch_add(1, std::memory_order_relaxed);
                    c->peer_write_closed = true;
                    // RDHUP stays asserted after half-close. Drop only that
                    // interest; preserve further full HUP, ERR, and writes.
                    epoll_event interest{};
                    interest.events = EPOLLERR | EPOLLHUP;
                    if (c->epollout_armed) interest.events |= EPOLLOUT;
                    interest.data.fd = fd;
                    if (epoll_ctl(ep_fd_, EPOLL_CTL_MOD, fd, &interest) != 0) {
                        close_conn(fd, c);
                        continue;
                    }
                }
                if (evf & EPOLLOUT) flush_conn(fd, c);
            }
        }
    }

    int ep_fd_ = -1;
    int wake_fd_ = -1;
    std::atomic<bool> stop_{false};
    std::thread io_thread_;
    std::mutex map_mu_;
    std::unordered_map<int, std::shared_ptr<Conn>> conns_;
    std::vector<std::shared_ptr<Conn>> pending_add_;
    std::vector<int> dirty_fds_;
    std::atomic<uint64_t> hup_events_{0};
    std::atomic<uint64_t> err_events_{0};
    std::atomic<uint64_t> rdhup_events_{0};
    std::atomic<uint64_t> dead_marked_{0};
};

// [AF:ADMIT] last line of a request that ended without a full reply. The engine's messages need no escaping.
std::string af_error_line(const nc::GenerationStats& stats) { return "{\"error\":\"" + stats.error + "\"}\n"; }
// [/AF]

// [AF:GRACEFUL_STOP]
int g_af_stop_fd = -1;
extern "C" void af_on_stop_signal(int) {
    const int saved = errno;
    const uint64_t one = 1;
    ssize_t r = write(g_af_stop_fd, &one, sizeof(one));
    (void)r;
    errno = saved;
}
// Waits for SIGTERM or SIGINT on a thread of its own, because a handler may do little more than write to the eventfd.
class AfStopWatch {
public:
    explicit AfStopWatch(std::function<void()> on_stop) {
        if (!af(AF_GRACEFUL_STOP) || (g_af_stop_fd = eventfd(0, EFD_CLOEXEC)) < 0) return;
        thread_ = std::thread([this, on_stop] {
            uint64_t v = 0;
            while (read(g_af_stop_fd, &v, sizeof(v)) < 0 && errno == EINTR) {}
            if (done_) return;
            on_stop();
            // Rank 0 waits for ever in a collective when rank 1 has ended first
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(af(AF_STOP_SEC));
            while (!done_) {
                if (af(AF_STOP_SEC) > 0 && std::chrono::steady_clock::now() > end) {
                    std::fprintf(stderr, "[daemon] Not stopped after %d s, ending the process\n", static_cast<int>(af(AF_STOP_SEC)));
                    std::_Exit(128 + SIGTERM);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
        struct sigaction sa {};
        sa.sa_handler = af_on_stop_signal;
        sa.sa_flags = SA_RESTART | static_cast<int>(SA_RESETHAND);  // a second signal ends the process at once
        sigaction(SIGTERM, &sa, nullptr);
        sigaction(SIGINT, &sa, nullptr);
    }
    ~AfStopWatch() {
        if (!thread_.joinable()) return;
        std::signal(SIGTERM, SIG_DFL);
        std::signal(SIGINT, SIG_DFL);
        done_ = true;
        af_on_stop_signal(0);
        thread_.join();
    }
private:
    std::atomic<bool> done_{false};
    std::thread thread_;
};
// [/AF]

void run_unix_socket_server(nc::NemoChonkEngine& engine, const std::string& sock_path) {
    std::signal(SIGPIPE, SIG_IGN);
    unlink(sock_path.c_str());
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) {
        std::perror("socket");
        std::exit(EXIT_FAILURE);
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        close(srv);
        std::exit(EXIT_FAILURE);
    }
    // [AF:AF_KV_ATTIC] When rank 0 runs as root to authenticate with spark-attic, hand socket/ring ownership to the host user.
    auto give_to_host_owner = [&](const char* path, bool set_mode) {
        if (geteuid() != 0) return;
        if (const char* owner = std::getenv("NC_IPC_OWNER")) {
            unsigned long uid = 0, gid = 0;
            if (std::sscanf(owner, "%lu:%lu", &uid, &gid) == 2) {
                if (chown(path, static_cast<uid_t>(uid), static_cast<gid_t>(gid)) != 0) {}
                if (set_mode && chmod(path, 0600) != 0) {}
                return;
            }
        }
        const size_t cut = sock_path.rfind('/');
        const std::string dir = (cut == std::string::npos) ? "." : (cut == 0 ? "/" : sock_path.substr(0, cut));
        struct stat st{};
        if (stat(dir.c_str(), &st) != 0 || chown(path, st.st_uid, st.st_gid) != 0) {
            std::fprintf(stderr, "[engine] chown %s: %s\n", path, std::strerror(errno));
        }
    };
    give_to_host_owner(sock_path.c_str(), true);
    // [/AF]
    if (listen(srv, 256) != 0) {
        std::perror("listen");
        close(srv);
        std::exit(EXIT_FAILURE);
    }
    char shm_name[128] = {};
    nc_shm_ring_name_from_sock(sock_path.c_str(), shm_name, sizeof(shm_name));
    nc_shm_ring_t* shm_ring = nc_shm_ring_create(shm_name);
    if (shm_ring) give_to_host_owner((std::string("/dev/shm") + shm_name).c_str(), false);
    std::printf("[daemon] Listening on Unix socket: %s (max_slots=%d concurrent sessions, shm_ring=%s)\n",
                sock_path.c_str(), engine.max_slots(), shm_ring ? shm_name : "disabled");
    std::fflush(stdout);

    std::atomic<bool> stop_flag{false};
    static const bool env_async_ipc = []() {
        const char* e = std::getenv("NC_ASYNC_IPC");
        return e ? (std::atoi(e) != 0) : true;
    }();
    AsyncIpcWriter async_writer;
    const bool use_async = env_async_ipc && async_writer.ok();
    // [AF:AF_PEER_WATCH]
    const nc::OnPeerFailure on_peer_failure([&async_writer](const std::string&) {
        async_writer.fail_all("{\"error\":\"the engine lost its other rank and has to be started again\"}\n");
    });
    // [/AF]
    std::printf("[daemon] IPC writer mode: %s\n", use_async ? "nonblocking epoll async" : "legacy blocking");
    std::fflush(stdout);

    // [AF:GRACEFUL_STOP]
    std::atomic<int> af_readers{0};  // detached reader threads that still use this frame
    AfStopWatch af_stop_watch([&] {
        std::printf("[daemon] Stopping: ending sessions and storing their prefixes\n");
        engine.af_request_stop(stop_flag);
        ::shutdown(srv, SHUT_RDWR);  // accept() returns
    });
    // [/AF]

    // Dedicated acceptor thread: handles /health immediately and dispatches generation requests
    // concurrently into the continuous-batching scheduler (zero head-of-line blocking!).
    std::thread accept_thread([&]() {
        while (!stop_flag.load(std::memory_order_relaxed)) {
            int cli = accept(srv, nullptr, nullptr);
            if (cli < 0) continue;

            // Spawn lightweight reader thread so large prompt uploads never block accept() or /health!
            ++af_readers; // [AF:GRACEFUL_STOP] [/AF]
            std::thread([&, cli]() {
                // [AF:GRACEFUL_STOP]
                struct Leave { std::atomic<int>& n; ~Leave() { --n; } } af_leave{af_readers};
                // [/AF]
                std::string req;
                char buf[8192];
                // [AF:LINE_READER]
                const bool af_reader = af(AF_LINE_READER) != 0;
                if (af_reader) nc::read_request_line([cli](char* p, size_t n) { return read(cli, p, n); }, req);
                // [/AF]
                while (!af_reader) { // [AF:LINE_READER] true upstream [/AF]
                    ssize_t n = read(cli, buf, sizeof(buf));
                    if (n <= 0) break;
                    req.append(buf, static_cast<size_t>(n));
                    if (req.find('\n') != std::string::npos) break;
                }

                if (req.empty()) {
                    close(cli);
                    return;
                }

                if (nc::af_is_command(req)) { send_all(cli, engine.af_admin(req)); close(cli); return; } // [AF:ADMIN] [/AF]
                if (req.find("\"health\"") != std::string::npos) {
                    auto m = engine.metrics_snapshot();
                    std::ostringstream os;
                    os << "{\"status\":\"ok\",\"device\":\"" << engine.device().name
                       << "\",\"sm\":\"" << engine.device().sm_major << "." << engine.device().sm_minor
                       << "\",\"vision\":" << (engine.has_vision() ? "true" : "false") << engine.af_health_fields() // [AF:HEALTH] [/AF]
                       << ",\"max_slots\":" << m.max_slots
                       << ",\"active_sessions\":" << m.active_sessions
                       << ",\"pending_requests\":" << m.pending_requests
                       << ",\"max_seq_len\":" << m.max_seq_len
                       << ",\"kv_used_tokens\":" << m.kv_used_tokens
                       << ",\"kv_capacity_tokens\":" << m.kv_capacity_tokens
                       << ",\"kv_paged\":" << (m.kv_paged ? "true" : "false")
                       << ",\"kv_used_pages\":" << m.kv_used_pages
                       << ",\"kv_total_pages\":" << m.kv_total_pages
                       << ",\"prompt_tokens_total\":" << m.prompt_tokens_total
                       << ",\"cached_tokens_total\":" << m.cached_tokens_total
                       << ",\"generation_tokens_total\":" << m.generation_tokens_total
                       << ",\"prefix_cache_hits\":" << m.prefix_cache_hits
                       << ",\"prefix_cache_queries\":" << m.prefix_cache_queries
                       << ",\"mtp_drafted_total\":" << m.mtp_drafted_total
                       << ",\"mtp_accepted_total\":" << m.mtp_accepted_total
                       << ",\"copy_draft_proposed_total\":" << m.copy_draft_proposed
                       << ",\"copy_draft_accepted_total\":" << m.copy_draft_accepted
                       << ",\"gpu_prefill_us_total\":" << m.gpu_prefill_us_total
                       << ",\"gpu_decode_us_by_b\":[";
                    for (int i = 0; i < nc::GPU_DECODE_BUCKETS; ++i) {
                        if (i != 0) os << ',';
                        os << m.gpu_decode_us_by_b[i];
                    }
                    os << "]"
                       << ",\"gpu_idle_us_total\":" << m.gpu_idle_us_total
                       << ",\"gpu_overhead_us_total\":" << m.gpu_overhead_us_total
                       << ",\"graph_capture_us_total\":" << m.graph_capture_us_total
                       << ",\"graph_capture_count_total\":" << m.graph_capture_count_total
                       << ",\"ipc_hup_events\":" << async_writer.hup_events()
                       << ",\"ipc_err_events\":" << async_writer.err_events()
                       << ",\"ipc_rdhup_events\":" << async_writer.rdhup_events()
                       << ",\"ipc_dead_marked\":" << async_writer.dead_marked();
                    // [AF:AF_KV_SPLIT]
                    if (m.kv_split) {
                        os << ",\"kv_split\":" << m.kv_split << ",\"kv_page_tokens\":" << m.kv_page_tokens
                           << ",\"kvs_gathers_total\":" << m.kvs_gathers << ",\"kvs_gathers_ahead_total\":" << m.kvs_gathers_ahead
                           << ",\"kvs_messages_total\":" << m.kvs_messages << ",\"kvs_bundles_total\":" << m.kvs_bundles;
                    }
                    // [/AF]
                    os << (m.af_session_disk.empty() ? "" : ",") << m.af_session_disk; // [AF:SESSION_DISK] [/AF]
                    os << "}\n";
                    send_all(cli, os.str());
                    close(cli);
                    return;
                }

                nc::ConcurrentRequest creq;
                const bool forced = req.find("\"tool_header_ids\"") != std::string::npos;
                if (forced) {
                    bool valid = false;
                    try {
                        valid = creq.tool_header.init(extract_json_int_array(req, "tool_header_ids"),
                                                      engine.weights().cfg.vocab_size);
                    } catch (const std::exception&) {
                        valid = false;
                    }
                    if (!valid) {
                        send_all(cli, "{\"error\":\"invalid tool_header_ids\"}\n");
                        close(cli);
                        return;
                    }
                }
                creq.prompt_ids     = extract_json_int_array(req, "prompt_ids");
                creq.prediction_ids = extract_json_int_array(req, "prediction_ids");
                if (!extract_json_images(req, shm_ring, creq.images)) {
                    send_all(cli, "{\"error\":\"image " + std::to_string(creq.images.size()) +
                                  " could not be read from shared memory or its file\"}\n");
                    close(cli);
                    return;
                }
                // Internal hint from the direct-answer handler. Only a two-token
                // suffix on a nonempty text prefix is currently supported.
                if (!forced && creq.images.empty() && creq.prompt_ids.size() > 2 &&
                    extract_json_num(req, "cache_before_suffix", 0) == 2) {
                    creq.cache_before_suffix = 2;
                }
                creq.params.temperature = static_cast<float>(extract_json_num(req, "temperature", 1.0));
                creq.params.top_p       = static_cast<float>(extract_json_num(req, "top_p", 1.0));
                creq.params.min_p       = static_cast<float>(extract_json_num(req, "min_p", 0.005));
                creq.params.max_tokens  = static_cast<int>(extract_json_num(req, "max_tokens", 512));
                creq.params.seed        = static_cast<uint64_t>(extract_json_num(req, "seed", 42));
                creq.params.greedy      = (creq.params.temperature <= 1e-6f);
                creq.params.stop_token_ids = extract_json_int_array(req, "stop_ids");
                const std::vector<int> think_ids = extract_json_int_array(req, "think_ids");
                const bool in_think_req = extract_json_num(req, "in_think", 0) != 0;
                if (think_ids.size() == 2) {
                    creq.think_budget.init(static_cast<int>(extract_json_num(req, "thinking_budget", 0)),
                                           think_ids[0], think_ids[1], in_think_req);
                }
                if (req.find("\"json_schema\"") != std::string::npos) {
                    std::string schema_str;
                    const int think_close_id = (think_ids.size() == 2) ? think_ids[1] : -1;
                    const int think_open_id =
                        nc::json_constraint_think_open_id(creq.prompt_ids, think_ids, in_think_req);
                    const int tool_call_id = static_cast<int>(extract_json_num(req, "json_tool_call_id", -1));
                    if (!extract_json_escaped_str(req, "json_schema", schema_str) ||
                        !creq.json_constraint.init(schema_str, in_think_req && think_close_id >= 0, think_close_id, 2,
                                                   think_open_id, tool_call_id)) {
                        send_all(cli, "{\"error\":\"invalid or unsupported json_schema\"}\n");
                        close(cli);
                        return;
                    }
                }

                if (use_async) {
                    auto conn = async_writer.register_conn(cli);
                    creq.on_token = [&async_writer, conn](int tok) -> bool {
                        char tmp[48];
                        int n = std::snprintf(tmp, sizeof(tmp), "{\"token\":%d}\n", tok);
                        return async_writer.enqueue(conn, tmp, static_cast<size_t>(n), false);
                    };
                    creq.cancelled = [conn] { return conn->dead.load(std::memory_order_acquire); }; // [AF:CANCEL_PROBE] [/AF]
                    creq.on_done = [&async_writer, conn, forced](const nc::GenerationStats& stats) {
                        // [AF:ADMIT]
                        if (!stats.error.empty()) {
                            const std::string e = af_error_line(stats);
                            async_writer.enqueue(conn, e.data(), e.size(), true);
                            return;
                        }
                        // [/AF]
                        std::ostringstream done;
                        done << "{\"done\":true,\"prompt_tokens\":" << stats.prompt_tokens
                             << (forced ? ",\"tool_header\":true" : "")
                             << ",\"cached_tokens\":" << stats.cached_tokens
                             << ",\"generated_tokens\":" << stats.generated_tokens
                             << ",\"prefill_ms\":" << stats.prefill_ms
                             << ",\"decode_ms\":" << stats.decode_ms
                             << ",\"prefill_tok_s\":" << stats.prefill_tok_s()
                             << ",\"decode_tok_s\":" << stats.decode_tok_s()
                             << ",\"mtp_accept_pct\":" << stats.mtp_accept_rate()
                             << ",\"mtp_cycles\":" << stats.mtp_cycles
                             << ",\"mtp_drafted\":" << stats.mtp_drafted
                             << ",\"mtp_accepted\":" << stats.mtp_accepted
                             << ",\"copy_draft_accepted\":" << stats.copy_draft_accepted
                             << ",\"copy_draft_proposed\":" << stats.copy_draft_proposed
                             << ",\"copy_len_prop\":[" << stats.copy_len_prop[0] << "," << stats.copy_len_prop[1] << "," << stats.copy_len_prop[2] << "," << stats.copy_len_prop[3] << "]"
                             << ",\"copy_len_acc\":[" << stats.copy_len_acc[0] << "," << stats.copy_len_acc[1] << "," << stats.copy_len_acc[2] << "," << stats.copy_len_acc[3] << "]}\n";
                        std::string s = done.str();
                        async_writer.enqueue(conn, s.data(), s.size(), true);
                    };
                } else {
                    auto legacy_dead = std::make_shared<std::atomic<bool>>(false);
                    creq.cancelled = [cli, legacy_dead]() {
                        return legacy_dead->load(std::memory_order_acquire) || socket_closed(cli);
                    };
                    creq.on_token = [cli, legacy_dead](int tok) -> bool {
                        std::string msg = "{\"token\":" + std::to_string(tok) + "}\n";
                        bool ok = send_all(cli, msg);
                        if (!ok) legacy_dead->store(true, std::memory_order_release);
                        return ok;
                    };
                    // [AF:CANCEL_PROBE]
                    creq.cancelled = [cli] { pollfd p{cli, 0, 0}; return poll(&p, 1, 0) > 0 && (p.revents & (POLLHUP | POLLERR)) != 0; };
                    // [/AF]
                    creq.on_done = [cli, forced](const nc::GenerationStats& stats) {
                        // [AF:ADMIT]
                        if (!stats.error.empty()) {
                            send_all(cli, af_error_line(stats));
                            close(cli);
                            return;
                        }
                        // [/AF]
                        std::ostringstream done;
                        done << "{\"done\":true,\"prompt_tokens\":" << stats.prompt_tokens
                             << (forced ? ",\"tool_header\":true" : "")
                             << ",\"cached_tokens\":" << stats.cached_tokens
                             << ",\"generated_tokens\":" << stats.generated_tokens
                             << ",\"prefill_ms\":" << stats.prefill_ms
                             << ",\"decode_ms\":" << stats.decode_ms
                             << ",\"prefill_tok_s\":" << stats.prefill_tok_s()
                             << ",\"decode_tok_s\":" << stats.decode_tok_s()
                             << ",\"mtp_accept_pct\":" << stats.mtp_accept_rate()
                             << ",\"mtp_cycles\":" << stats.mtp_cycles
                             << ",\"mtp_drafted\":" << stats.mtp_drafted
                             << ",\"mtp_accepted\":" << stats.mtp_accepted
                             << ",\"copy_draft_accepted\":" << stats.copy_draft_accepted
                             << ",\"copy_draft_proposed\":" << stats.copy_draft_proposed
                             << ",\"copy_len_prop\":[" << stats.copy_len_prop[0] << "," << stats.copy_len_prop[1] << "," << stats.copy_len_prop[2] << "," << stats.copy_len_prop[3] << "]"
                             << ",\"copy_len_acc\":[" << stats.copy_len_acc[0] << "," << stats.copy_len_acc[1] << "," << stats.copy_len_acc[2] << "," << stats.copy_len_acc[3] << "]}\n";
                        send_all(cli, done.str());
                        close(cli);
                    };
                }

                engine.enqueue_request(std::move(creq));
            }).detach();
        }
    });

    // Main thread owns the GPU continuous-batching scheduler loop!
    engine.run_concurrent_scheduler(stop_flag);
    accept_thread.join();
    // [AF:GRACEFUL_STOP] a reader stuck on a silent client must not keep the process alive
    for (int i = 0; i < 100 && af_readers > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    async_writer.af_flush(2000);
    // [/AF]
    close(srv);
    if (shm_ring) nc_shm_ring_destroy(shm_ring);
}

void print_usage(const char* prog) {
    std::printf(
        "NemoChonk-Nano / NemoChonk-Flash Custom SM120/SM121 CUDA Engine\n"
        "Usage: %s --model-dir <path> [options]\n\n"
        "Options:\n"
        "  --model-dir <path>      Directory containing consolidated-*.safetensors & params.json\n"
        "  --weight-overlay <path> Optional .safetensors overlay (or dir with overlay.safetensors)\n"
        "  --tp <N>                Tensor-parallel world size: 1 (default), 2, or 4\n"
        "  --rank <R>              Tensor-parallel rank in 0..tp-1 (default: 0)\n"
        "  --master <IP>           Rank-0 bootstrap master IP (default: 127.0.0.1)\n"
        "  --master-port <P>       Rank-0 bootstrap TCP port (default: 29591)\n"
        "  --pca-sidecar <path>    Optional PCA-64 draft LM head sidecar (from scripts/build_pca_head.py)\n"
        "  --gdp-quant <mode>      GDP projection precision: bf16 | mxfp8 (default) | mxfp4\n"
        "  --lm-head-quant <mode>  LM head precision: bf16 | mxfp8 (default)\n"
        "  --trunk-quant <mode>    Shared/Dense/SparseMQA precision: bf16 | mxfp8 (default)\n"
        "  --max-seq-len <N>       KV cache length (default: 131072, max: 1048576)\n"
        "  --max-batch <N>         Prefill macro-chunk size (default: 4096)\n"
        "  --slots <N>             Max concurrent sequence slots (default: 4)\n"
        "  --mtp <0..3>            MTP speculative tokens per cycle (default: 3)\n"
        "  --no-overlap            Disable dual-stream Shortcut MoE overlap\n"
        "  --serve-socket <path>   Run persistent Unix-domain NDJSON IPC daemon (rank 0)\n"
        "  --prompt-ids <csv>      Run single CLI generation from comma-separated token IDs\n"
        "  --bench [prompt_len]    Run synthetic prefill + decode + MTP throughput benchmark\n"
        "  --max-tokens <N>        Tokens to generate (default: 128)\n"
        "  --temperature <T>       Sampling temperature (default: 1.0, 0 for greedy)\n"
        "  --min-p <P>             Min-p threshold (default: 0.005)\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    nc::RuntimeConfig rt;
    nc::SamplingParams sp;
    std::string sock_path;
    std::string prompt_csv;
    bool run_bench = false;
    int bench_prompt_len = 2048;

    if (const char* e = std::getenv("NC_TP_WORLD"))       rt.tp_world       = std::atoi(e);
    if (const char* e = std::getenv("NC_TP_RANK"))        rt.tp_rank        = std::atoi(e);
    if (const char* e = std::getenv("NC_TP_MASTER"))      rt.tp_master      = e;
    if (const char* e = std::getenv("NC_TP_MASTER_PORT")) rt.tp_master_port = std::atoi(e);

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_arg = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model-dir")           rt.model_dir = next_arg();
        else if (a == "--weight-overlay") rt.weight_overlay_path = next_arg();
        else if (a == "--tp")             rt.tp_world = std::stoi(next_arg());
        else if (a == "--rank")           rt.tp_rank = std::stoi(next_arg());
        else if (a == "--master")         rt.tp_master = next_arg();
        else if (a == "--master-port")    rt.tp_master_port = std::stoi(next_arg());
        else if (a == "--pca-sidecar")    rt.pca_sidecar_path = next_arg();
        else if (a == "--gdp-quant")      rt.gdp_quant = parse_quant(next_arg());
        else if (a == "--lm-head-quant")  rt.lm_head_quant = parse_quant(next_arg());
        else if (a == "--trunk-quant")    rt.trunk_quant = parse_quant(next_arg());
        else if (a == "--max-seq-len")    rt.max_seq_len = std::stoi(next_arg());
        else if (a == "--max-batch")      rt.max_batch_tokens = std::stoi(next_arg());
        else if (a == "--slots")          rt.max_slots = std::stoi(next_arg());
        else if (a == "--mtp")            rt.mtp_steps = std::stoi(next_arg());
        else if (a == "--no-overlap")     rt.enable_shortcut_overlap = false;
        else if (a == "--serve-socket")   sock_path = next_arg();
        else if (a == "--prompt-ids")     prompt_csv = next_arg();
        else if (a == "--max-tokens")     sp.max_tokens = std::stoi(next_arg());
        else if (a == "--temperature")    sp.temperature = std::stof(next_arg());
        else if (a == "--min-p")          sp.min_p = std::stof(next_arg());
        else if (a == "--bench") {
            run_bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') bench_prompt_len = std::stoi(argv[++i]);
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (rt.model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    // [AF:AF_RDMA_CPU_FENCE] before the first thread exists, because threads inherit the mask of their creator
    if (rt.tp_world > 1 && af(AF_RDMA_CPU_FENCE) != 0) {
        const int cpu = nc::af_proxy_cpu();
        const bool ok = nc::af_cpu_fence(cpu);
        std::printf("[af] %s %s for the RDMA proxy.\n", ok ? "Reserved" : "Could not reserve", nc::af_describe_cpu(cpu).c_str());
    }
    // [/AF]

    sp.greedy = (sp.temperature <= 1e-6f);

    nc::af_log_start(rt.tp_rank); // [AF:AF_LOG_KNOBS]
    nc::af_ring_start(rt.tp_rank); // [AF:OP_RING] [/AF]

    nc::NemoChonkEngine engine;
    if (!engine.init(rt)) {
        std::fprintf(stderr, "[error] Engine initialization failed.\n");
        return 1;
    }

    if (rt.tp_world > 1 && rt.tp_rank > 0) {
        engine.run_tp_worker_loop();
        return 0;
    }

    if (!sock_path.empty()) {
        run_unix_socket_server(engine, sock_path);
        return 0;
    }

    std::vector<int> prompt_ids;
    if (run_bench) {
        prompt_ids.resize(bench_prompt_len);
        for (int i = 0; i < bench_prompt_len; ++i) prompt_ids[i] = 100 + (i % 5000);
    } else if (!prompt_csv.empty()) {
        prompt_ids = parse_int_list(prompt_csv);
    } else {
        prompt_ids = {1, 1000, 2000, 3000};
    }

    auto stats = engine.generate(prompt_ids, sp, [&](int tok) -> bool {
        if (!run_bench) {
            std::printf("%d ", tok);
            std::fflush(stdout);
        }
        return true;
    });
    if (!run_bench) std::printf("\n");

    std::printf("\n=== NemoChonk-Nano Performance ===\n"
                "  Prompt tokens    : %d  (%.1f tok/s, TTFT %.1f ms)\n"
                "  Generated tokens : %d  (%.1f tok/s, %.1f ms)\n"
                "  MTP stats        : %d cycles, %d/%d accepted (%.1f%%)\n",
                stats.prompt_tokens, stats.prefill_tok_s(), stats.prefill_ms,
                stats.generated_tokens, stats.decode_tok_s(), stats.decode_ms,
                stats.mtp_cycles, stats.mtp_accepted, stats.mtp_drafted, stats.mtp_accept_rate());
    return 0;
}
