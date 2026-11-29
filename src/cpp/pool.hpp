// Persistent worker pool for the per-point loops. Work is always cut into the same fixed number
// of chunks (independent of the number of threads) and per-chunk partial sums are combined in
// chunk order by the caller, so results are repeatable and do not depend on the thread count.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace dtvo {

class Pool {
public:
    // size: DTVO_POOL_THREADS if set, else min(6, cores)
    static Pool& get() {
        static Pool p([] {
            const char* e = std::getenv("DTVO_POOL_THREADS");
            if (e && std::atoi(e) > 0) return (unsigned)std::atoi(e);
            return std::max(1u, std::min(6u, std::thread::hardware_concurrency()));
        }());
        return p;
    }

    // pool for the distance maps (many independent jobs): DTVO_DT_THREADS if set, else min(8, cores)
    static Pool& dt() {
        static Pool p([] {
            const char* e = std::getenv("DTVO_DT_THREADS");
            if (e && std::atoi(e) > 0) return (unsigned)std::atoi(e);
            return std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
        }());
        return p;
    }

    // run fn(c) for c in [0, n_chunks); returns when all are done. One job at a time. Each job has
    // its own counters, and run() returns only once no worker holds the job any more, so a slow
    // worker can never take a chunk of the next job with the previous one's state.
    void run(int n_chunks, const std::function<void(int)>& fn) {
        if (n_chunks <= 1 || workers_.empty()) {
            for (int c = 0; c < n_chunks; ++c) fn(c);
            return;
        }
        std::lock_guard<std::mutex> one(submit_);
        Job job(&fn, n_chunks);
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = &job;
            ++gen_;
        }
        cv_.notify_all();
        work(job);
        std::unique_lock<std::mutex> lk(m_);
        job_ = nullptr;   // workers that wake up later find no job
        done_cv_.wait(lk, [&] { return job.done.load() == job.n && active_ == 0; });
    }

    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }

private:
    struct Job {
        Job(const std::function<void(int)>* f, int n_) : fn(f), n(n_) {}
        const std::function<void(int)>* fn;
        int n;
        std::atomic<int> next{0}, done{0};
    };

    explicit Pool(unsigned n) {
        for (unsigned i = 1; i < n; ++i) workers_.emplace_back([this] { loop(); });
    }

    void work(Job& j) {
        for (int c; (c = j.next.fetch_add(1)) < j.n;) {
            (*j.fn)(c);
            if (j.done.fetch_add(1) + 1 == j.n) {
                std::lock_guard<std::mutex> lk(m_);
                done_cv_.notify_all();
            }
        }
    }

    void loop() {
        unsigned seen = 0;
        while (true) {
            Job* j;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                j = job_;
                if (j == nullptr) continue;
                ++active_;
            }
            work(*j);
            {
                std::lock_guard<std::mutex> lk(m_);
                --active_;
            }
            done_cv_.notify_all();
        }
    }

    std::vector<std::thread> workers_;
    std::mutex m_, submit_;
    std::condition_variable cv_, done_cv_;
    Job* job_ = nullptr;
    int active_ = 0;
    unsigned gen_ = 0;
    bool stop_ = false;
};

constexpr int CHUNKS = 8;   // fixed: results do not depend on the thread count

inline int chunk_begin(int n, int c) { return (int)((long long)n * c / CHUNKS); }

// run fn(begin, end, chunk) over [0, n) in CHUNKS pieces (in parallel if n is large enough)
inline void parallel_chunks(int n, const std::function<void(int, int, int)>& fn, int min_parallel = 1500) {
    auto body = [&](int c) { fn(chunk_begin(n, c), chunk_begin(n, c + 1), c); };
    if (n < min_parallel) {
        for (int c = 0; c < CHUNKS; ++c) body(c);
    } else {
        Pool::get().run(CHUNKS, body);
    }
}

}  // namespace dtvo
