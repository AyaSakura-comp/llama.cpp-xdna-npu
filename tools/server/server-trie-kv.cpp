#include "server-trie-kv.h"

#include "log.h"
#include "vendor/hash/hash.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>

namespace fs = std::filesystem;

static int32_t lcp_tokens(const llama_token * a, size_t na, const llama_token * b, size_t nb) {
    const size_t n = std::min(na, nb);
    size_t i = 0;
    // whole blocks first: memcmp compares many tokens at a time
    const size_t blk = 128;
    while (i + blk <= n && std::memcmp(a + i, b + i, blk * sizeof(llama_token)) == 0) {
        i += blk;
    }
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return (int32_t) i;
}

static double now_unix_sec() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

static std::string now_hms_str() {
    const std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
    return std::string(buf);
}

//
// server_kv_radix_trie
//

server_kv_radix_trie::server_kv_radix_trie()
    : root(std::make_unique<node>()) {}

void server_kv_radix_trie::insert(
        const std::vector<llama_token> & ids,
        const std::vector<int32_t> &     points,
        const std::string &              ref,
        int32_t                          end) {
    node * cur = root.get();
    size_t i   = 0;
    std::vector<node *> path = { cur };

    while (i < ids.size()) {
        const llama_token first = ids[i];
        auto it = cur->kids.find(first);
        if (it == cur->kids.end()) {
            auto kid = std::make_unique<node>();
            kid->depth = (int32_t) i;
            kid->edge.assign(ids.begin() + i, ids.end());
            node * kid_ptr = kid.get();
            cur->kids.emplace(first, std::move(kid));
            path.push_back(kid_ptr);
            break;
        }

        node * kid = it->second.get();
        const int32_t k = lcp_tokens(kid->edge.data(), kid->edge.size(), ids.data() + i, ids.size() - i);
        if ((size_t) k < kid->edge.size()) {
            // Split edge at k into a new inner node `mid`
            auto mid = std::make_unique<node>();
            mid->depth   = (int32_t) i;
            mid->max_end = kid->max_end;
            mid->edge.assign(kid->edge.begin(), kid->edge.begin() + k);

            const int32_t split_pos = (int32_t) i + k;
            std::vector<std::pair<std::string, int32_t>> stay_kid;
            for (auto & pt : kid->points) {
                if (pt.second <= split_pos) {
                    mid->points.push_back(std::move(pt));
                } else {
                    stay_kid.push_back(std::move(pt));
                }
            }
            kid->points = std::move(stay_kid);

            std::vector<llama_token> rem_edge(kid->edge.begin() + k, kid->edge.end());
            kid->edge  = std::move(rem_edge);
            kid->depth = split_pos;

            const llama_token kid_head = kid->edge[0];
            std::unique_ptr<node> owned_kid = std::move(it->second);
            node * mid_ptr = mid.get();
            mid->kids.emplace(kid_head, std::move(owned_kid));
            it->second = std::move(mid);
            kid = mid_ptr;
        }

        cur = kid;
        i += (size_t) k;
        path.push_back(cur);
    }

    for (const int32_t p : points) {
        if (p <= 0) {
            continue;
        }
        node * holder = root.get();
        for (node * n : path) {
            if (n->depth < p && p <= n->depth + (int32_t) n->edge.size()) {
                holder = n;
                break;
            }
        }
        holder->points.emplace_back(ref, p);
    }

    // the tokens of the file stop at the last node of the path
    for (node * n : path) {
        n->max_end = std::max(n->max_end, end);
    }
    path.back()->stops.emplace_back(ref, end);
}

void server_kv_radix_trie::remove(const std::vector<llama_token> & ids, const std::string & ref) {
    // the nodes that insert() went through with these tokens
    std::vector<node *> path = { root.get() };
    size_t i = 0;
    while (i < ids.size()) {
        node * cur = path.back();
        auto it = cur->kids.find(ids[i]);
        if (it == cur->kids.end()) {
            break;
        }
        node * kid = it->second.get();
        const int32_t k = lcp_tokens(kid->edge.data(), kid->edge.size(), ids.data() + i, ids.size() - i);
        if ((size_t) k < kid->edge.size()) {
            break;
        }
        path.push_back(kid);
        i += (size_t) k;
    }

    auto drop = [&](std::vector<std::pair<std::string, int32_t>> & v) {
        v.erase(std::remove_if(v.begin(), v.end(),
                               [&](const std::pair<std::string, int32_t> & pt) { return pt.first == ref; }),
                v.end());
    };
    for (node * n : path) {
        drop(n->points);
        drop(n->stops);
    }

    // From the deepest node up: a node with no file left goes, and a node with one kid where no file stops joins
    // that kid. The tree is then the same as one built from the files that are left.
    for (size_t d = path.size(); d-- > 0;) {
        node * n = path[d];
        if (d > 0 && n->stops.empty() && n->kids.size() <= 1) {
            node * parent = path[d - 1];
            const llama_token head = n->edge[0];
            if (n->kids.empty()) {
                parent->kids.erase(head);
                continue;
            }
            std::unique_ptr<node> kid = std::move(n->kids.begin()->second);
            kid->edge.insert(kid->edge.begin(), n->edge.begin(), n->edge.end());
            kid->depth = n->depth;
            kid->points.insert(kid->points.end(), n->points.begin(), n->points.end());
            parent->kids[head] = std::move(kid); // frees n
            continue;
        }
        int32_t max_end = 0;
        for (const auto & st : n->stops) {
            max_end = std::max(max_end, st.second);
        }
        for (const auto & kv : n->kids) {
            max_end = std::max(max_end, kv.second->max_end);
        }
        n->max_end = max_end;
    }
}

std::tuple<std::string, int32_t, int32_t> server_kv_radix_trie::match(
        const std::vector<llama_token> & ids,
        int32_t                          max_pos) const {
    const node * cur = root.get();
    int32_t i        = 0;
    std::string best_ref;
    int32_t best_pos  = 0;
    bool best_is_node = false;

    auto is_better = [&](const std::pair<std::string, int32_t> & pt, int32_t lim) {
        if (pt.second > lim || pt.second >= max_pos || pt.second <= 0 || pt.second < best_pos) {
            return false;
        }
        const bool pt_is_node = pt.first.find("_node_") != std::string::npos;
        if (pt.second == best_pos) {
            // the same position: a node wins, then the smaller name
            if (pt_is_node != best_is_node) {
                if (!pt_is_node) {
                    return false;
                }
            } else if (!(pt.first < best_ref)) {
                return false;
            }
        }
        best_is_node = pt_is_node;
        return true;
    };

    while (true) {
        const int32_t reach = (cur == root.get()) ? i : (cur->depth + (int32_t) cur->edge.size());
        for (const auto & pt : cur->points) {
            if (is_better(pt, reach)) {
                best_ref = pt.first;
                best_pos = pt.second;
            }
        }
        if ((size_t) i >= ids.size()) {
            return { best_ref, best_pos, i };
        }
        auto it = cur->kids.find(ids[i]);
        if (it == cur->kids.end()) {
            return { best_ref, best_pos, i };
        }
        const node * kid = it->second.get();
        const int32_t k = lcp_tokens(kid->edge.data(), kid->edge.size(), ids.data() + i, ids.size() - i);
        if ((size_t) k < kid->edge.size()) {
            for (const auto & pt : kid->points) {
                if (is_better(pt, i + k)) {
                    best_ref = pt.first;
                    best_pos = pt.second;
                }
            }
            return { best_ref, best_pos, i + k };
        }
        cur = kid;
        i += k;
    }
}

void server_kv_radix_trie::diverge(
        const std::vector<llama_token> &           ids,
        std::vector<std::pair<int32_t, int32_t>> & out) const {
    const node * cur = root.get();
    int32_t i        = 0;
    while (true) {
        const node * next = nullptr;
        int32_t k = 0;
        if ((size_t) i < ids.size()) {
            auto it = cur->kids.find(ids[i]);
            if (it != cur->kids.end()) {
                next = it->second.get();
                k    = lcp_tokens(next->edge.data(), next->edge.size(), ids.data() + i, ids.size() - i);
            }
        }
        // the files that stop here and the ones on the other branches share i tokens with ids
        bool    any = false;
        int32_t end = 0;
        for (const auto & st : cur->stops) {
            end = any ? std::max(end, st.second) : st.second;
            any = true;
        }
        for (const auto & kv : cur->kids) {
            if (kv.second.get() != next) {
                end = any ? std::max(end, kv.second->max_end) : kv.second->max_end;
                any = true;
            }
        }
        if (any) {
            out.emplace_back(i, end);
        }
        if (next == nullptr) {
            return;
        }
        if ((size_t) k < next->edge.size()) {
            out.emplace_back(i + k, next->max_end);
            return;
        }
        cur = next;
        i += k;
    }
}

//
// server_trie_kv
//

std::string server_trie_kv::compute_namespace(const common_params & params) {
    std::ostringstream oss;
    oss << "ltrie-v1|" << params.model.path;
    std::error_code ec;
    if (!params.model.path.empty() && fs::exists(params.model.path, ec)) {
        const auto sz = fs::file_size(params.model.path, ec);
        const auto wt = fs::last_write_time(params.model.path, ec).time_since_epoch().count();
        oss << ":" << sz << ":" << wt;
    }
    oss << "|tk=" << (int) params.cache_type_k
        << "|tv=" << (int) params.cache_type_v
        << "|fa=" << (int) params.flash_attn_type
        << "|swa=" << (params.swa_full ? 1 : 0);
    const std::string key = oss.str();
    return hash_sha256_hex(key.data(), key.size()).substr(0, 12);
}

server_trie_kv::server_trie_kv(
        const std::string & folder_in,
        const std::string & ns_in,
        uint64_t            max_bytes_in,
        int32_t             min_gain_in,
        int32_t             split_min_in,
        int32_t             root_min_in,
        llama_token         turn_token_in,
        llama_token         tail_role_in,
        int32_t             n_slots)
    : folder(folder_in),
      ns(ns_in),
      prefix("ltrie_" + ns_in + "_"),
      max_bytes(max_bytes_in),
      min_gain(std::max<int32_t>(1, min_gain_in)),
      split_min(std::max<int32_t>(1, split_min_in)),
      root_min(std::max<int32_t>(1, root_min_in)),
      turn_token(turn_token_in),
      tail_role(tail_role_in),
      holders(std::max<int32_t>(1, n_slots)) {
    if (!folder.empty() && folder.back() != '/' && folder.back() != '\\') {
        folder.push_back('/');
    }
    std::error_code ec;
    fs::create_directories(folder, ec);
    state_path     = folder + prefix + "state.json";
    decisions_path = folder + "ltrie-kv.jsonl";

    // files that a server left when it stopped during a save or before the reaper was done
    for (const auto & dir_ent : fs::directory_iterator(folder, ec)) {
        if (ec || !dir_ent.is_regular_file(ec)) {
            continue;
        }
        const std::string name = dir_ent.path().filename().string();
        if (name.size() > prefix.size() + 4 && name.compare(0, prefix.size(), prefix) == 0 &&
            (name.compare(name.size() - 4, 4, ".tmp") == 0 || name.compare(name.size() - 4, 4, ".del") == 0)) {
            reap(dir_ent.path().string());
        }
    }

    load_state();
    refresh();
    const auto dropped = enforce_quota({});
    if (!dropped.empty()) {
        SRV_INF("trie-kv: startup quota dropped %zu stale snapshot(s)\n", dropped.size());
    }
    SRV_INF("trie-kv enabled: %zu file(s) (%s*.bin) in %s, quota %.2f GiB, min_gain=%d, split_min=%d, root_min=%d, turn_token=%d\n",
            files.size(), prefix.c_str(), folder.c_str(),
            (double) max_bytes / (1024.0 * 1024.0 * 1024.0),
            min_gain, split_min, root_min, (int) turn_token);
}

server_trie_kv::~server_trie_kv() {
    if (state_dirty) {
        save_state();
    }
    if (reaper) {
        {
            std::lock_guard<std::mutex> lock(reaper->mutex);
            reaper->stop = true;
        }
        reaper->cv.notify_all();
        reaper->thread.join();
    }
}

void server_trie_kv::reap(const std::string & filepath) {
    if (!reaper) {
        reaper = std::make_unique<reaper_t>();
        reaper->thread = std::thread([r = reaper.get()]() {
            std::unique_lock<std::mutex> lock(r->mutex);
            while (true) {
                r->cv.wait(lock, [&]() { return r->stop || !r->paths.empty(); });
                if (r->paths.empty()) {
                    return; // stop, and all files are removed
                }
                const std::string path = std::move(r->paths.front());
                r->paths.pop_front();
                lock.unlock();
                std::error_code ec;
                fs::remove(path, ec);
                lock.lock();
            }
        });
    }
    {
        std::lock_guard<std::mutex> lock(reaper->mutex);
        reaper->paths.push_back(filepath);
    }
    reaper->cv.notify_one();
}

void server_trie_kv::remove_later(const std::string & filepath) {
    std::error_code ec;
    if (!fs::exists(filepath, ec)) {
        return;
    }
    const std::string trash = filepath + "." + std::to_string(++n_trash) + ".del";
    fs::remove(trash, ec);
    fs::rename(filepath, trash, ec);
    if (ec) {
        fs::remove(filepath, ec);
        return;
    }
    reap(trash);
}

bool server_trie_kv::write_points_footer(const std::string & filepath, const std::vector<int32_t> & points) {
    std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
    if (!ofs) {
        return false;
    }
    const uint32_t count = (uint32_t) points.size();
    if (count > 0) {
        ofs.write(reinterpret_cast<const char *>(points.data()), (std::streamsize) (count * sizeof(int32_t)));
    }
    const uint32_t magic = LLAMA_TRIE_KV_FOOTER_MAGIC;
    ofs.write(reinterpret_cast<const char *>(&count), sizeof(count));
    ofs.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
    ofs.flush();
    return (bool) ofs;
}

bool server_trie_kv::read_file_points(
        const std::string &        filepath,
        std::vector<llama_token> & ids_out,
        std::vector<int32_t> &     points_out) {
    ids_out.clear();
    points_out.clear();

    std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const std::streamoff end_pos = ifs.tellg();
    if (end_pos < (std::streamoff) (sizeof(uint32_t) * 3)) {
        return false;
    }
    const uint64_t file_size = (uint64_t) end_pos;
    ifs.seekg(0, std::ios::beg);

    uint32_t magic    = 0;
    uint32_t version  = 0;
    uint32_t n_packed = 0;
    if (!ifs.read(reinterpret_cast<char *>(&magic),    sizeof(magic))   ||
        !ifs.read(reinterpret_cast<char *>(&version),  sizeof(version)) ||
        !ifs.read(reinterpret_cast<char *>(&n_packed), sizeof(n_packed))) {
        return false;
    }
    if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION || n_packed == 0) {
        return false;
    }
    const uint64_t packed_bytes = (uint64_t) n_packed * sizeof(llama_token);
    if (12ULL + packed_bytes > file_size || n_packed > (16U << 20)) {
        return false;
    }

    llama_tokens packed(n_packed);
    if (!ifs.read(reinterpret_cast<char *>(packed.data()), (std::streamsize) packed_bytes)) {
        return false;
    }

    try {
        server_tokens stoks = server_tokens::deserialize(packed, false);
        if (stoks.has_media() || stoks.empty()) {
            return false;
        }
        const llama_tokens & raw = stoks.get_tokens();
        for (llama_token t : raw) {
            if (t == LLAMA_TOKEN_NULL) {
                return false;
            }
        }
        ids_out = raw;
    } catch (...) {
        return false;
    }

    // Check optional TRKV footer at EOF (8 + 4*count bytes)
    if (file_size >= 12ULL + packed_bytes + 8ULL) {
        ifs.seekg((std::streamoff) (file_size - 8ULL), std::ios::beg);
        uint32_t count      = 0;
        uint32_t trkv_magic = 0;
        if (ifs.read(reinterpret_cast<char *>(&count),      sizeof(count)) &&
            ifs.read(reinterpret_cast<char *>(&trkv_magic), sizeof(trkv_magic)) &&
            trkv_magic == LLAMA_TRIE_KV_FOOTER_MAGIC && count > 0 && count <= 1024 &&
            file_size >= 12ULL + packed_bytes + 8ULL + (uint64_t) count * sizeof(int32_t)) {
            ifs.seekg((std::streamoff) (file_size - 8ULL - (uint64_t) count * sizeof(int32_t)), std::ios::beg);
            points_out.resize(count);
            if (ifs.read(reinterpret_cast<char *>(points_out.data()), (std::streamsize) (count * sizeof(int32_t)))) {
                std::vector<int32_t> clean;
                clean.reserve(points_out.size() + 1);
                for (int32_t p : points_out) {
                    if (p > 0 && p <= (int32_t) ids_out.size()) {
                        clean.push_back(p);
                    }
                }
                clean.push_back((int32_t) ids_out.size());
                std::sort(clean.begin(), clean.end());
                clean.erase(std::unique(clean.begin(), clean.end()), clean.end());
                points_out = std::move(clean);
                return true;
            }
            points_out.clear();
        }
    }

    points_out.push_back((int32_t) ids_out.size());
    return true;
}

void server_trie_kv::load_state() {
    used.clear();
    std::ifstream ifs(state_path);
    if (!ifs) {
        return;
    }
    try {
        const std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const json j = json::parse(content);
        if (j.is_object()) {
            for (const auto & [k, v] : j.items()) {
                if (v.is_number()) {
                    used[k] = v.get<double>();
                }
            }
        }
    } catch (...) {
    }
}

void server_trie_kv::save_state() {
    state_dirty = false;
    t_state_us  = ggml_time_us();
    json j = json::object();
    for (const auto & kv : used) {
        if (files.find(kv.first) != files.end()) {
            j[kv.first] = kv.second;
        }
    }
    const std::string tmp = state_path + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) {
            return;
        }
        ofs << j.dump();
        ofs.flush();
        if (!ofs) {
            return;
        }
    }
    std::error_code ec;
    fs::rename(tmp, state_path, ec);
}

void server_trie_kv::touch(const std::string & name) {
    if (name.empty()) {
        return;
    }
    // the state file gets the time later: a write of it also moves the time stamp of the folder
    used[name]  = now_unix_sec();
    state_dirty = true;
}

void server_trie_kv::log_decision(const json & rec) const {
    if (decisions_path.empty()) {
        return;
    }
    std::ofstream ofs(decisions_path, std::ios::app);
    if (ofs) {
        ofs << rec.dump() << "\n";
    }
}

int64_t server_trie_kv::folder_mtime() const {
    std::error_code ec;
    const auto t = fs::last_write_time(folder, ec);
    return ec ? -1 : (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

void server_trie_kv::sync() {
    // a new, removed or renamed file moves the time stamp of the folder
    if (folder_mtime() != dir_mtime) {
        refresh();
    }
}

void server_trie_kv::index_add(const std::string & name, file_entry && fe) {
    index_remove(name); // the tokens of an older version of the file leave the trees
    fe.end = file_end(fe.ids, fe.points, fe.is_node);
    const file_entry & e = files.emplace(name, std::move(fe)).first->second;
    if (bad.find(name) == bad.end()) {
        trie.insert(e.ids, e.points, name, e.end);
        if (e.is_node) {
            node_trie.insert(e.ids, e.points, name, e.end);
        }
    }
}

void server_trie_kv::index_remove(const std::string & name) {
    const auto it = files.find(name);
    if (it == files.end()) {
        return;
    }
    if (bad.find(name) == bad.end()) {
        trie.remove(it->second.ids, name);
        if (it->second.is_node) {
            node_trie.remove(it->second.ids, name);
        }
    }
    files.erase(it);
}

void server_trie_kv::refresh() {
    // the time stamp from before the read: a change during the read shows at the next sync()
    const int64_t mtime_dir = folder_mtime();
    std::error_code ec;
    if (!fs::exists(folder, ec)) {
        return;
    }
    fs::directory_iterator dir_it(folder, ec);
    if (ec) {
        return;
    }

    std::unordered_set<std::string> seen;
    std::vector<other_file>         others_now;
    const std::string node_prefix = prefix + "node_";

    for (const auto & dir_ent : dir_it) {
        if (ec || !dir_ent.is_regular_file(ec)) {
            continue;
        }
        const std::string name = dir_ent.path().filename().string();
        if (name.size() <= 10 || name.compare(0, 6, "ltrie_") != 0 || name.compare(name.size() - 4, 4, ".bin") != 0) {
            continue;
        }
        const bool own = name.compare(0, prefix.size(), prefix) == 0;
        if (own && name.size() <= prefix.size() + 4) {
            continue;
        }
        const uint64_t fsize = dir_ent.file_size(ec);
        if (ec) {
            continue;
        }
        const auto ftime = dir_ent.last_write_time(ec);
        if (ec) {
            continue;
        }
        const int64_t mtime_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(ftime.time_since_epoch()).count();
        if (!own) {
            // a snapshot of another model version: the quota counts it and drops it first
            others_now.push_back({ mtime_ns, name, fsize });
            continue;
        }
        seen.insert(name);

        auto it = files.find(name);
        if (it != files.end() && it->second.size == fsize && it->second.mtime == mtime_ns) {
            continue;
        }

        std::vector<llama_token> ids;
        std::vector<int32_t>     pts;
        if (!read_file_points(dir_ent.path().string(), ids, pts)) {
            continue;
        }

        file_entry fe;
        fe.ids     = std::move(ids);
        fe.points  = std::move(pts);
        fe.size    = fsize;
        fe.mtime   = mtime_ns;
        fe.is_node = (name.compare(0, node_prefix.size(), node_prefix) == 0);
        index_add(name, std::move(fe));

        if (used.find(name) == used.end()) {
            used[name]  = now_unix_sec();
            state_dirty = true;
        }
    }

    for (auto it = files.begin(); it != files.end(); ) {
        if (seen.find(it->first) == seen.end()) {
            const std::string gone = it->first;
            ++it;
            index_remove(gone);
        } else {
            ++it;
        }
    }

    std::sort(others_now.begin(), others_now.end(), [](const other_file & a, const other_file & b) {
        return a.mtime != b.mtime ? a.mtime < b.mtime : a.name < b.name;
    });
    others    = std::move(others_now);
    dir_mtime = mtime_dir;
    t_scan_us = ggml_time_us();
}

void server_trie_kv::mark_bad(const std::string & filename) {
    if (filename.empty() || !bad.insert(filename).second) {
        return;
    }
    // the trees hold only the files that the planner can offer
    const auto it = files.find(filename);
    if (it != files.end()) {
        trie.remove(it->second.ids, filename);
        if (it->second.is_node) {
            node_trie.remove(it->second.ids, filename);
        }
    }
}

int32_t server_trie_kv::boundary(const std::vector<llama_token> & ids, int32_t after) const {
    if (turn_token >= 0) {
        std::vector<int32_t> turns;
        for (int32_t i = after + 1; i < (int32_t) ids.size(); ++i) {
            if (ids[i] == turn_token) {
                turns.push_back(i);
            }
        }
        if (!turns.empty()) {
            int32_t at = turns.back();
            if (tail_role >= 0 && turns.size() > 1) {
                const int32_t prev = turns[turns.size() - 2];
                bool has_non_sys_before = false;
                for (int32_t i = 0; i < prev; ++i) {
                    if (ids[i] == turn_token && i + 1 < (int32_t) ids.size() && ids[i + 1] != tail_role) {
                        has_non_sys_before = true;
                        break;
                    }
                }
                if (has_non_sys_before && prev + 1 < (int32_t) ids.size() && ids[prev + 1] == tail_role) {
                    at = prev;
                }
            }
            return at;
        }
    }
    return (int32_t) ids.size() > after ? (int32_t) ids.size() : -1;
}

int32_t server_trie_kv::first_turn(const std::vector<llama_token> & ids) const {
    if (turn_token < 0) {
        return -1;
    }
    int32_t open_idx = -1;
    for (int32_t i = 0; i < std::min<int32_t>((int32_t) ids.size(), 8); ++i) {
        if (ids[i] == turn_token) {
            open_idx = i;
            break;
        }
    }
    const int32_t start_i = (open_idx >= 0) ? (open_idx + 1) : 1;
    for (int32_t i = start_i; i < (int32_t) ids.size(); ++i) {
        if (ids[i] == turn_token) {
            // Skip consecutive leading system/preamble blocks (e.g. Qwen4's automatic
            // "<|im_start|>system\nReasoning effort is set to ..." + tools block before the
            // user's system prompt) so the golden base captures the entire system prefix.
            if (tail_role >= 0 && i + 1 < (int32_t) ids.size() && ids[i + 1] == tail_role) {
                continue;
            }
            return i;
        }
    }
    return -1;
}

int32_t server_trie_kv::file_end(const std::vector<llama_token> & ids, const std::vector<int32_t> & points, bool is_node) const {
    if (is_node) {
        return points.empty() ? (int32_t) ids.size() : points.back();
    }
    const int32_t b = boundary(ids, 0);
    return (b > 0) ? b : (int32_t) ids.size();
}

int32_t server_trie_kv::branch_point(
        const std::vector<llama_token> & ids,
        const std::vector<std::pair<const std::vector<llama_token> *, int32_t>> & paths) const {
    std::vector<std::pair<int32_t, int32_t>> shared;
    shared.reserve(paths.size());
    for (const auto & item : paths) {
        const auto & other = *item.first;
        shared.emplace_back(lcp_tokens(other.data(), other.size(), ids.data(), ids.size()), item.second);
    }
    return branch_cut(ids, shared);
}

int32_t server_trie_kv::branch_cut(
        const std::vector<llama_token> &           ids,
        std::vector<std::pair<int32_t, int32_t>> & shared) const {
    const bool has_turn_tok = turn_token >= 0 && std::find(ids.begin(), ids.end(), turn_token) != ids.end();

    int32_t cut = -1;
    if (!has_turn_tok) {
        // Raw /completion prompt without chat turn markers: align shared prefix to 256-token boundary
        for (const auto & item : shared) {
            const int32_t c   = item.first;
            const int32_t end = item.second;
            if (c >= root_min && c < end && c < (int32_t) ids.size()) {
                const int32_t aligned = (c >= 512) ? ((c / 256) * 256) : c;
                if (aligned >= root_min) {
                    cut = std::max(cut, aligned);
                }
            }
        }
        return cut;
    }

    // The cut of a pair is the last turn token at or before its shared part, when the other path goes on after it.
    // Longest shared part first: the turn token can only move back, so one walk back over ids serves all pairs
    // and the first pair with a cut has the largest one.
    std::sort(shared.begin(), shared.end(), [](const std::pair<int32_t, int32_t> & a, const std::pair<int32_t, int32_t> & b) {
        return a.first > b.first;
    });
    int32_t from   = -1; // the last search went back from here
    int32_t last_t = -1; // and found this turn token (-1: none)
    for (const auto & item : shared) {
        const int32_t lim = std::min<int32_t>(item.first, (int32_t) ids.size() - 1);
        if (from < 0 || lim > from || lim < last_t) {
            from   = lim;
            last_t = -1;
            for (int32_t i = lim; i >= 0; --i) {
                if (ids[i] == turn_token) {
                    last_t = i;
                    break;
                }
            }
        }
        if (last_t <= 8) {
            break;
        }
        if (last_t < item.second) {
            cut = last_t;
            break;
        }
    }
    return cut;
}

std::string server_trie_kv::make_node_filename(const llama_token * data, size_t n) const {
    const std::string hex = hash_sha256_hex(data, n * sizeof(llama_token)).substr(0, 16);
    return prefix + "node_" + hex + ".bin";
}

std::string server_trie_kv::make_leaf_filename() const {
    const std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    static thread_local std::mt19937_64 rng{ std::random_device{}() };
    const uint32_t rnd = (uint32_t) rng();
    char buf[64];
    std::snprintf(buf, sizeof(buf), "leaf_%02d%02d%02d%02d%02d_%08x.bin",
                  tm_buf.tm_mon + 1, tm_buf.tm_mday, tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec, rnd);
    return prefix + buf;
}

std::vector<server_trie_kv_node_cut> server_trie_kv::compute_node_cuts(
        const std::vector<llama_token> & ids,
        int32_t                          start,
        int32_t                          r_node,
        int32_t                          branch,
        bool                             has_media) const {
    std::vector<server_trie_kv_node_cut> out;
    int32_t have = std::max<int32_t>(r_node, 0);

    // For multimodal tasks, `ids` is strictly the pure-text prefix before the first
    // media chunk, so any cut at `at <= ids.size()` is still strictly before prompt end.
    const int32_t max_at = has_media ? (int32_t) ids.size() : ((int32_t) ids.size() - 2);
    if (max_at < root_min) {
        return out;
    }

    struct cut_cand {
        int32_t      at;
        const char * kind;
        bool         is_golden;
    };
    std::vector<cut_cand> cands;
    const int32_t ft = first_turn(ids);
    if (ft > 0) {
        cands.push_back({ ft, "golden", true });
    }
    if (branch > 0 && branch != ft) {
        cands.push_back({ branch, "branch", false });
    }
    std::sort(cands.begin(), cands.end(), [](const cut_cand & a, const cut_cand & b) {
        if (a.at != b.at) {
            return a.at < b.at;
        }
        return a.is_golden && !b.is_golden;
    });

    for (const auto & cand : cands) {
        const int32_t at = cand.at;
        if (start > at || at < root_min || at > max_at) {
            continue;
        }
        // Always materialize a golden system boundary past `have` even if an older
        // checkpoint/branch lies within split_min; branches still require split_min spacing.
        const bool ok = cand.is_golden ? (at > have) : (at - have >= split_min);
        if (!ok) {
            continue;
        }
        const std::string fname = make_node_filename(ids.data(), (size_t) at);
        if (files.find(fname) == files.end()) {
            out.push_back({ at, cand.kind, fname });
        }
        have = std::max(have, at);
    }
    return out;
}

std::vector<int32_t> server_trie_kv::compute_extra_checkpoints(
        const std::vector<llama_token> & ids,
        int32_t                          start,
        bool                             has_media,
        int32_t                          ckpt_step) const {
    std::vector<int32_t> out;
    if (ids.empty()) {
        return out;
    }

    const int32_t max_pos = has_media ? (int32_t) ids.size() : ((int32_t) ids.size() - 2);

    // 1. Inside long leading system/tools blocks (before first_turn), add checkpoints at
    //    intermediate system turn boundaries and periodic ckpt_step intervals so partially
    //    shared system prompts can still resume from golden nodes.
    const int32_t ft = first_turn(ids);
    if (ft >= root_min && ft <= max_pos && start < ft) {
        std::vector<int32_t> sys_turns;
        if (turn_token >= 0) {
            for (int32_t i = root_min; i < ft; ++i) {
                if (ids[i] == turn_token) {
                    sys_turns.push_back(i);
                    if (i > start) {
                        out.push_back(i);
                    }
                }
            }
        }
        if (ckpt_step >= root_min) {
            for (int32_t p = ckpt_step; p < ft; p += ckpt_step) {
                if (p - start < split_min || p < root_min || (ft - p) < split_min) {
                    continue;
                }
                bool too_close = false;
                for (int32_t st : sys_turns) {
                    if (std::abs(p - st) < split_min) {
                        too_close = true;
                        break;
                    }
                }
                if (!too_close) {
                    out.push_back(p);
                }
            }
        }
    }

    // 2. Trailing control/effort system turn right before the final assistant turn:
    //    checkpoint right before it so the next turn reuses all preceding context.
    if (!has_media && turn_token >= 0 && tail_role >= 0) {
        std::vector<int32_t> turns;
        for (int32_t i = 1; i < (int32_t) ids.size(); ++i) {
            if (ids[i] == turn_token) {
                turns.push_back(i);
            }
        }
        if (turns.size() > 1) {
            const int32_t prev = turns[turns.size() - 2];
            if (prev >= start && prev > 0 && prev <= max_pos &&
                prev + 1 < (int32_t) ids.size() && ids[prev + 1] == tail_role) {
                bool has_non_sys_before = false;
                for (int32_t i = 0; i < prev; ++i) {
                    if (ids[i] == turn_token && i + 1 < (int32_t) ids.size() && ids[i + 1] != tail_role) {
                        has_non_sys_before = true;
                        break;
                    }
                }
                if (has_non_sys_before) {
                    out.push_back(prev);
                }
            }
        }
    }

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::map<std::string, double> server_trie_kv::compute_last_used() const {
    std::map<std::string, double> last;
    for (const auto & kv : files) {
        auto u = used.find(kv.first);
        last[kv.first] = (u != used.end()) ? u->second : 0.0;
    }
    for (const auto & kv : files) {
        if (!kv.second.is_node || kv.second.points.empty()) {
            continue;
        }
        const int32_t at = kv.second.points.front();
        double max_t = last[kv.first];
        for (const auto & other : files) {
            if (other.first == kv.first || (int32_t) other.second.ids.size() < at) {
                continue;
            }
            if (lcp_tokens(other.second.ids.data(), other.second.ids.size(),
                           kv.second.ids.data(), kv.second.ids.size()) >= at) {
                auto u = used.find(other.first);
                if (u != used.end()) {
                    max_t = std::max(max_t, u->second);
                }
            }
        }
        last[kv.first] = max_t;
    }
    return last;
}

std::vector<std::string> server_trie_kv::enforce_quota(
        const std::unordered_set<std::string> & keep_set,
        bool                                    dry_run) {
    std::vector<std::string> dropped;
    if (max_bytes == 0) {
        return dropped;
    }
    sync();

    // 1. The other `ltrie_<other_ns>_*.bin` files go first, oldest first (never touch Strata's `trie_*` files)
    uint64_t total = 0;
    for (const auto & kv : files) {
        total += kv.second.size;
    }
    for (const auto & o : others) {
        total += o.size;
    }

    size_t n_gone = 0;
    for (const auto & o : others) {
        if (total <= max_bytes) {
            break;
        }
        if (!dry_run) {
            remove_later(folder + o.name);
        }
        total = (total > o.size) ? (total - o.size) : 0;
        dropped.push_back(o.name);
        ++n_gone;
    }
    if (!dry_run) {
        others.erase(others.begin(), others.begin() + (std::ptrdiff_t) n_gone);
    }

    // within the quota no file of this model goes: skip the last-used scan, it compares every node with every file
    if (total <= max_bytes) {
        if (!dropped.empty() && !dry_run) {
            save_state();
        }
        return dropped;
    }

    const auto last = compute_last_used();
    std::vector<std::string> order;
    order.reserve(files.size());
    for (const auto & kv : files) {
        order.push_back(kv.first);
    }
    // a node is shared by many conversations and costs a long read to make again: one in recent use goes after all leaves
    const double t_recent = now_unix_sec() - 24.0 * 3600.0;
    auto is_recent_node = [&](const std::string & name) {
        return files.at(name).is_node && last.at(name) >= t_recent;
    };
    std::sort(order.begin(), order.end(), [&](const std::string & a, const std::string & b) {
        const bool ra = is_recent_node(a);
        const bool rb = is_recent_node(b);
        if (ra != rb) {
            return !ra && rb;
        }
        const double la = last.at(a);
        const double lb = last.at(b);
        if (la != lb) {
            return la < lb;
        }
        const bool na = files.at(a).is_node;
        const bool nb = files.at(b).is_node;
        if (na != nb) {
            return !na && nb; // leaves before nodes
        }
        return a < b;
    });

    for (const std::string & name : order) {
        if (total <= max_bytes) {
            break;
        }
        if (keep_set.find(name) != keep_set.end()) {
            continue;
        }
        const uint64_t sz = files.at(name).size;
        if (!dry_run) {
            remove_later(folder + name);
            used.erase(name);
            index_remove(name);
        }
        total = (total > sz) ? (total - sz) : 0;
        dropped.push_back(name);
    }

    if (!dropped.empty() && !dry_run) {
        save_state();
    }
    return dropped;
}

server_trie_kv_plan server_trie_kv::plan(
        const std::vector<llama_token> &              ids,
        bool                                          keep,
        int32_t                                       requested_id_slot,
        const std::vector<server_trie_kv_slot_state> & slot_states,
        bool                                          has_media) {
    server_trie_kv_plan out;
    out.keep      = keep;
    out.has_media = has_media;

    if (slot_states.empty()) {
        return out;
    }
    if ((int32_t) holders.size() < (int32_t) slot_states.size()) {
        holders.resize(slot_states.size());
    }

    // 1. Check whether any requested/free slot is available first
    int32_t target_req_slot = -1;
    if (requested_id_slot >= 0) {
        target_req_slot = requested_id_slot % (int32_t) slot_states.size();
        for (const auto & st : slot_states) {
            if (st.id == target_req_slot && st.is_processing) {
                out.id_slot = target_req_slot; // caller will defer
                return out;
            }
        }
    } else {
        bool any_idle = false;
        for (const auto & st : slot_states) {
            if (!st.is_processing) {
                any_idle = true;
                break;
            }
        }
        if (!any_idle) {
            return out; // caller will defer
        }
    }

    const int64_t t0 = ggml_time_us();
    sync();

    // 2. Match the snapshots: the trees of the index are in memory
    const int32_t match_lim = has_media ? ((int32_t) ids.size() + 1) : (int32_t) ids.size();
    auto [best_file, r_disk, common]   = trie.match(ids, match_lim);
    auto [best_node, r_node, n_common] = node_trie.match(ids, match_lim);
    (void) best_node;
    (void) n_common;

    // the branch point: the tree gives the files in groups, the last prompts and the slots are compared one by one
    std::vector<std::pair<int32_t, int32_t>> shared;
    shared.reserve(recent.size() + holders.size() + 16);
    trie.diverge(ids, shared);
    for (const auto & r : recent) {
        shared.emplace_back(lcp_tokens(r.first.data(), r.first.size(), ids.data(), ids.size()), r.second);
    }
    for (const auto & h : holders) {
        if (!h.tokens.empty() && h.end_pos > 0) {
            shared.emplace_back(lcp_tokens(h.tokens.data(), h.tokens.size(), ids.data(), ids.size()), h.end_pos);
        }
    }
    const int32_t cut = branch_cut(ids, shared);

    // 3. Pick the slot
    //    a slot that already holds this conversation is used in place
    //    any other request gets a spare slot and takes its prefix from VRAM or from disk, so the other conversations stay live
    auto is_dirty = [&](int32_t id) {
        const auto & h = holders[id];
        return h.dirty && !h.owner.empty() && unkept.find(h.owner) == unkept.end();
    };
    // lower is cheaper to overwrite: empty, then saved or scratch, then a live conversation
    auto spare_rank = [&](const server_trie_kv_slot_state & st) {
        return st.n_tokens == 0 ? 0 : (is_dirty(st.id) ? 2 : 1);
    };

    const server_trie_kv_slot_state * cont  = nullptr; // holds this conversation
    const server_trie_kv_slot_state * src   = nullptr; // longest reusable prefix in VRAM
    const server_trie_kv_slot_state * spare = nullptr; // cheapest slot to overwrite
    bool    busy_cont = false;
    int32_t busy_cut  = 0;

    for (const auto & st : slot_states) {
        if (st.is_processing) {
            if (target_req_slot < 0) {
                if (st.task_end > 0 && st.n_common >= st.task_end) {
                    busy_cont = true;
                }
                if (st.task_cut > 0 && st.n_common >= st.task_cut) {
                    busy_cut = std::max(busy_cut, st.task_cut);
                }
            }
            continue;
        }
        if (target_req_slot >= 0 && st.id != target_req_slot) {
            continue;
        }
        const auto & h = holders[st.id];
        if (st.r_live > 0 && h.end_pos > 0 && st.n_common >= h.end_pos &&
            (cont == nullptr || st.r_live > cont->r_live ||
             (st.r_live == cont->r_live && st.t_last_used > cont->t_last_used))) {
            cont = &st;
        }
        if (src == nullptr || st.r_live > src->r_live ||
            (st.r_live == src->r_live && st.t_last_used < src->t_last_used)) {
            src = &st;
        }
        if (spare == nullptr || spare_rank(st) < spare_rank(*spare) ||
            (spare_rank(st) == spare_rank(*spare) && st.t_last_used < spare->t_last_used)) {
            spare = &st;
        }
    }

    if (src == nullptr) {
        return out;
    }

    if (cont == nullptr) {
        // the conversation is live in a slot that is still working, or that slot is about to save the node this prompt starts from
        if (busy_cont || busy_cut >= std::max(r_disk, src->r_live) + min_gain) {
            return out; // caller will defer
        }
    }

    const server_trie_kv_slot_state * chosen = nullptr;
    int32_t max_r_live = 0;
    if (cont != nullptr) {
        chosen     = cont;
        max_r_live = cont->r_live;
    } else {
        chosen     = spare;
        max_r_live = std::max(src->r_live, spare->r_live);
    }

    const bool do_restore = (!best_file.empty() && r_disk >= max_r_live + min_gain);
    const bool continuing = (cont != nullptr && !do_restore);

    if (cont == nullptr && !do_restore && src->r_live > spare->r_live) {
        out.id_copy_slot = src->id;
        ++stat_forks;
    }

    out.applied    = true;
    out.id_slot    = chosen->id;
    out.r_live     = (out.id_copy_slot >= 0) ? max_r_live : chosen->r_live;
    out.r_disk     = r_disk;
    out.common     = common;
    out.branch_cut = cut;
    out.trie_ms    = (ggml_time_us() - t0) / 1000.0;

    auto & h_chosen = holders[chosen->id];

    // Drop scratch unkept conversation if we are not continuing it
    if (!h_chosen.owner.empty() && unkept.find(h_chosen.owner) != unkept.end() &&
        !continuing && !(out.id_copy_slot < 0 && out.r_live > 0 && out.r_live >= h_chosen.end_pos)) {
        const std::string old_unkept = h_chosen.owner;
        unkept.erase(old_unkept);
        h_chosen.owner.clear();
        h_chosen.dirty = false;
        if (best_file != old_unkept) {
            remove_later(folder + old_unkept);
            index_remove(old_unkept);
        }
    }

    int32_t start = out.r_live;
    if (do_restore) {
        out.restore_file = best_file;
        start = r_disk;
        ++stat_hits;
    } else {
        if (!best_file.empty() && r_disk > 0 && r_disk >= out.r_live) {
            touch(best_file);
        }
        if (out.r_live > 0) {
            ++stat_hits;
        }
    }

    // 4. Compute Golden Base + Branch node cuts and extra checkpoints
    out.node_cuts         = compute_node_cuts(ids, start, r_node, cut, has_media);
    out.extra_checkpoints = compute_extra_checkpoints(ids, start, has_media);

    // a leaf that another slot keeps live belongs to that slot
    auto is_held = [&](const std::string & name, int32_t id_skip) {
        for (int32_t i = 0; i < (int32_t) holders.size(); ++i) {
            if (i != id_skip && holders[i].owner == name) {
                return true;
            }
        }
        return false;
    };

    // 5. Assign leaf owner filename (reuse existing leaf if continuing past its end_pos
    //    or strictly extending an incomplete prefill; media slots cannot own disk leaves)
    std::string owner;
    const auto it_best   = best_file.empty() ? files.end() : files.find(best_file);
    const bool best_leaf = it_best != files.end() && !it_best->second.is_node;
    const int32_t best_end = best_leaf ? it_best->second.end : 0;
    if (has_media) {
        owner.clear();
    } else if (out.node_cuts.empty() && best_leaf && r_disk >= best_end &&
               (do_restore || out.r_live >= best_end || !is_held(best_file, chosen->id))) {
        // the prompt has all of this leaf: it is the same conversation, also when it is read again from a shallower state
        owner = best_file;
    } else if (!do_restore && out.id_copy_slot < 0 && out.r_live > 0 &&
               !h_chosen.owner.empty() && h_chosen.owner.find("_leaf_") != std::string::npos &&
               ((out.node_cuts.empty() && (continuing || out.r_live >= h_chosen.end_pos)) ||
                (!h_chosen.tokens.empty() && out.r_live >= (int32_t) h_chosen.tokens.size()))) {
        owner = h_chosen.owner;
    } else {
        owner = make_leaf_filename();
    }

    if (!owner.empty() && !keep && (unkept.find(owner) != unkept.end() || files.find(owner) == files.end())) {
        unkept.insert(owner);
    }
    out.owner_file = owner;

    // 6. Save-Before-Evict if chosen slot holds a dirty leaf belonging to ANOTHER conversation
    if (h_chosen.dirty && !h_chosen.owner.empty() && h_chosen.owner != owner &&
        unkept.find(h_chosen.owner) == unkept.end()) {
        out.evict_save_file = h_chosen.owner;
    }

    if (!ids.empty()) {
        const int32_t rec_end = has_media ? (int32_t) ids.size() : boundary(ids, 0);
        recent.emplace_back(ids, rec_end);
        while (recent.size() > 16) {
            recent.pop_front();
        }
    }

    return out;
}

void server_trie_kv::on_evict_saved(int32_t id_slot, const std::string & filename, int32_t n_tokens, double ms, bool is_idle) {
    if (id_slot >= 0 && id_slot < (int32_t) holders.size()) {
        if (holders[id_slot].owner == filename) {
            holders[id_slot].dirty = false;
        }
    }
    ++stat_evict_saves;
    refresh();
    touch(filename);
    SRV_INF("trie-kv: saved %d tokens of %s from slot %d %s (%.1f ms)\n",
            n_tokens, filename.c_str(), id_slot, is_idle ? "while idle" : "before eviction", ms);
}

void server_trie_kv::on_evict_started(int32_t id_slot, const std::string & filename) {
    if (id_slot >= 0 && id_slot < (int32_t) holders.size() && holders[id_slot].owner == filename) {
        holders[id_slot].dirty = false;
    }
}

void server_trie_kv::on_evict_written(int32_t id_slot, const std::string & filename, int32_t n_tokens, double ms_copy, double ms_write) {
    // the slot can hold a newer state of the conversation at this time: its holder does not change
    ++stat_evict_saves;
    refresh();
    touch(filename);
    SRV_INF("trie-kv: saved %d tokens of %s from slot %d before eviction (copy %.1f ms, then a thread wrote the file in %.1f ms)\n",
            n_tokens, filename.c_str(), id_slot, ms_copy, ms_write);
}

int32_t server_trie_kv::idle_save_slot(const std::vector<server_trie_kv_slot_state> & slot_states) const {
    // same order as plan(): an empty slot, then a saved or scratch one, then the least recently used conversation
    const server_trie_kv_slot_state * spare = nullptr;
    for (const auto & st : slot_states) {
        if (st.is_processing) {
            return -1;
        }
        if (st.n_tokens == 0 || pending_evict_file(st.id).empty()) {
            return -1;
        }
        if (spare == nullptr || st.t_last_used < spare->t_last_used) {
            spare = &st;
        }
    }
    return spare == nullptr ? -1 : spare->id;
}

void server_trie_kv::on_restored(int32_t id_slot, const std::string & filename) {
    ++stat_restores;
    sync();
    auto it = files.find(filename);
    if (id_slot >= 0 && id_slot < (int32_t) holders.size() && it != files.end()) {
        holders[id_slot].owner   = it->second.is_node ? "" : filename;
        holders[id_slot].dirty   = false;
        holders[id_slot].tokens  = it->second.ids;
        holders[id_slot].end_pos = file_end(it->second.ids, it->second.points, it->second.is_node);
    }
    touch(filename);
}

void server_trie_kv::on_node_saved(const server_trie_kv_node_cut & cut, double save_ms) {
    ++stat_nodes_created;
    refresh();
    touch(cut.filename);
    SRV_INF("trie-kv: materialized %s node %s at %d tokens (%.1f ms)\n",
            cut.kind.c_str(), cut.filename.c_str(), cut.at, save_ms);
}

void server_trie_kv::on_task_finished(
        int32_t                                      id_slot,
        const std::string &                          owner_file,
        const std::vector<llama_token> &             slot_tokens,
        const server_trie_kv_plan &                  plan,
        const std::vector<server_trie_kv_node_cut> & saved_cuts,
        int32_t                                      engine_reused,
        int32_t                                      engine_read,
        double                                       engine_read_ms,
        double                                       restore_ms,
        double                                       evict_save_ms,
        bool                                         has_media,
        const json &                                 extra) {
    if (id_slot >= 0 && id_slot < (int32_t) holders.size()) {
        auto & h = holders[id_slot];
        if (has_media || owner_file.empty()) {
            h = holder_state{};
        } else {
            h.owner   = owner_file;
            h.dirty   = true;
            h.tokens  = slot_tokens;
            h.end_pos = boundary(slot_tokens, 0);
            // Ensure at most one live slot claims the same leaf owner
            for (int32_t b = 0; b < (int32_t) holders.size(); ++b) {
                if (b != id_slot && holders[b].owner == owner_file) {
                    holders[b].owner.clear();
                    holders[b].dirty = false;
                }
            }
        }
    }

    sync();
    if (!has_media && !owner_file.empty()) {
        touch(owner_file);
    }

    std::unordered_set<std::string> keep_set;
    if (!has_media && !owner_file.empty()) {
        keep_set.insert(owner_file);
    }
    for (const auto & h : holders) {
        if (!h.owner.empty()) {
            keep_set.insert(h.owner);
        }
    }
    const auto dropped = enforce_quota(keep_set);

    // The answer is out. The state file is written here, at most once in rescan_us, and the folder is read again
    // after a change of this function and when the last read is old: a file that changed in place does not move
    // the time stamp of the folder.
    {
        const int64_t t_now = ggml_time_us();
        bool changed = !dropped.empty();
        if (state_dirty && t_now - t_state_us >= rescan_us) {
            save_state();
            changed = true;
        }
        if (changed || t_now - t_scan_us >= rescan_us) {
            refresh();
        }
    }

    json rec = {
        { "t",              now_hms_str() },
        { "slot",           id_slot },
        { "tokens",         engine_reused + engine_read },
        { "live",           plan.r_live },
        { "disk",           plan.r_disk },
        { "common",         plan.common },
        { "branch",         plan.branch_cut },
        { "trie_ms",        plan.trie_ms },
        { "files",          files.size() },
        { "owner",          owner_file.size() > prefix.size() ? owner_file.substr(prefix.size()) : owner_file },
        { "engine_reused",  engine_reused },
        { "engine_read",    engine_read },
        { "engine_read_ms", engine_read_ms },
    };
    if (has_media || plan.has_media) {
        rec["media"] = true;
    }
    if (!plan.restore_file.empty()) {
        rec["action"]      = "restore";
        rec["disk_file"]   = plan.restore_file.size() > prefix.size() ? plan.restore_file.substr(prefix.size()) : plan.restore_file;
        rec["restore_ms"]  = restore_ms;
    } else if (plan.id_copy_slot >= 0) {
        rec["action"]      = "vram_fork";
        rec["copy_slot"]   = plan.id_copy_slot;
        rec["fork_ms"]     = restore_ms;
    } else if (plan.r_live > 0) {
        rec["action"]      = "live_hit";
    } else {
        rec["action"]      = "cold";
    }
    if (!plan.evict_save_file.empty()) {
        rec["evict_saved"]   = plan.evict_save_file.size() > prefix.size() ? plan.evict_save_file.substr(prefix.size()) : plan.evict_save_file;
        rec["evict_save_ms"] = evict_save_ms;
    }
    if (!saved_cuts.empty()) {
        json cuts_j = json::array();
        for (const auto & c : saved_cuts) {
            cuts_j.push_back({ { "kind", c.kind }, { "at", c.at }, { "file", c.filename.substr(prefix.size()) } });
        }
        rec["nodes_created"] = std::move(cuts_j);
    }
    if (!dropped.empty()) {
        rec["dropped"] = dropped;
    }
    if (extra.is_object()) {
        for (const auto & [key, val] : extra.items()) {
            rec[key] = val;
        }
    }
    log_decision(rec);
}

void server_trie_kv::on_slot_reset_external(int32_t id_slot) {
    if (id_slot >= 0 && id_slot < (int32_t) holders.size()) {
        holders[id_slot] = holder_state{};
    }
}

int32_t server_trie_kv::n_tokens_of(const std::string & filename) const {
    const auto it = files.find(filename);
    return it == files.end() ? 0 : (int32_t) it->second.ids.size();
}

std::string server_trie_kv::pending_evict_file(int32_t id_slot) const {
    if (id_slot >= 0 && id_slot < (int32_t) holders.size()) {
        const auto & h = holders[id_slot];
        if (h.dirty && !h.owner.empty() && unkept.find(h.owner) == unkept.end()) {
            return h.owner;
        }
    }
    return "";
}

json server_trie_kv::to_json(const llama_vocab * vocab) const {
    server_kv_radix_trie trie;
    uint64_t total_bytes = 0;
    size_t   n_nodes_f   = 0;
    size_t   n_leaves_f  = 0;
    for (const auto & kv : files) {
        if (bad.find(kv.first) != bad.end()) {
            continue;
        }
        trie.insert(kv.second.ids, kv.second.points, kv.first);
        total_bytes += kv.second.size;
        if (kv.second.is_node) {
            ++n_nodes_f;
        } else {
            ++n_leaves_f;
        }
    }

    auto preview_tokens = [&](const std::vector<llama_token> & edge) -> std::string {
        if (!vocab || edge.empty()) {
            return "";
        }
        std::string s;
        const size_t lim = std::min<size_t>(edge.size(), 16);
        for (size_t i = 0; i < lim && s.size() < 60; ++i) {
            char buf[64];
            const int n = llama_token_to_piece(vocab, edge[i], buf, sizeof(buf), 0, true);
            if (n > 0) {
                s.append(buf, (size_t) n);
            }
        }
        for (char & c : s) {
            if (c == '\n' || c == '\r' || c == '\t') {
                c = ' ';
            }
        }
        if (s.size() > 60) {
            s.resize(60);
        }
        return s;
    };

    std::ostringstream tree_txt;
    auto walk = [&](auto & self, const server_kv_radix_trie::node * n, const std::string & indent) -> json {
        const int32_t end = n->depth + (int32_t) n->edge.size();
        const std::string prev = preview_tokens(n->edge);
        if (n == trie.get_root()) {
            tree_txt << indent << "(root)\n";
        } else {
            tree_txt << indent << "[" << n->depth << ".." << end << "] " << prev << "\n";
        }

        std::map<std::string, std::vector<int32_t>> by_file;
        for (const auto & pt : n->points) {
            by_file[pt.first].push_back(pt.second);
        }
        json pts_j = json::array();
        for (auto & kv : by_file) {
            std::sort(kv.second.begin(), kv.second.end());
            const auto & fe = files.at(kv.first);
            const std::string short_name = kv.first.size() > prefix.size() ? kv.first.substr(prefix.size()) : kv.first;
            tree_txt << indent << "  * " << (fe.is_node ? "node " : "leaf ") << short_name
                     << " resume_at=" << json(kv.second).dump()
                     << " (" << std::fixed << std::setprecision(1) << (double) fe.size / (1024.0 * 1024.0) << " MiB)\n";
            pts_j.push_back({
                { "file",      short_name },
                { "kind",      fe.is_node ? "node" : "leaf" },
                { "points",    kv.second },
                { "size_mib",  (double) fe.size / (1024.0 * 1024.0) },
            });
        }

        std::vector<const server_kv_radix_trie::node *> sorted_kids;
        sorted_kids.reserve(n->kids.size());
        for (const auto & kv : n->kids) {
            sorted_kids.push_back(kv.second.get());
        }
        std::sort(sorted_kids.begin(), sorted_kids.end(), [](const auto * a, const auto * b) {
            if (a->depth != b->depth) {
                return a->depth < b->depth;
            }
            return (a->edge.empty() ? -1 : a->edge[0]) < (b->edge.empty() ? -1 : b->edge[0]);
        });

        json kids_j = json::array();
        for (const auto * k : sorted_kids) {
            kids_j.push_back(self(self, k, indent + "  "));
        }

        return json{
            { "depth",   n->depth },
            { "end",     end },
            { "preview", prev },
            { "files",   std::move(pts_j) },
            { "kids",    std::move(kids_j) },
        };
    };

    json root_json = walk(walk, trie.get_root(), "");

    json holders_j = json::array();
    for (size_t i = 0; i < holders.size(); ++i) {
        holders_j.push_back({
            { "slot",    i },
            { "owner",   holders[i].owner.size() > prefix.size() ? holders[i].owner.substr(prefix.size()) : holders[i].owner },
            { "dirty",   holders[i].dirty },
            { "tokens",  holders[i].tokens.size() },
            { "end_pos", holders[i].end_pos },
        });
    }

    return json{
        { "enabled",       true },
        { "namespace",     ns },
        { "folder",        folder },
        { "max_gb",        (double) max_bytes / (1024.0 * 1024.0 * 1024.0) },
        { "used_mib",      (double) total_bytes / (1024.0 * 1024.0) },
        { "files",         files.size() },
        { "node_files",    n_nodes_f },
        { "leaf_files",    n_leaves_f },
        { "hits",          stat_hits },
        { "restores",      stat_restores },
        { "evict_saves",   stat_evict_saves },
        { "nodes_created", stat_nodes_created },
        { "forks",         stat_forks },
        { "min_gain",      min_gain },
        { "split_min",     split_min },
        { "root_min",      root_min },
        { "turn_token",    turn_token },
        { "holders",       std::move(holders_j) },
        { "tree",          std::move(root_json) },
        { "tree_text",     tree_txt.str() },
    };
}
