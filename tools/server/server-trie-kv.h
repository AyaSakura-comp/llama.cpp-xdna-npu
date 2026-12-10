#pragma once

#include "server-common.h"

#include "common.h"
#include "json.h"
#include "llama.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

//
// Native C++ port of Strata's serve/trie_kv.py for llama-server:
// Passive prefix-tree (Radix Trie) KV + Gated DeltaNet / recurrent state cache.
//
// - Index holds ONLY token IDs + resume points read from snapshot headers/footers (never touches K/V payload).
// - The index and its trees stay in memory between requests. The folder is read again only when its time stamp
//   moved (a file came, went or got a new name), and about once a minute after a request.
// - Nodes exist only at exact saved checkpoints / end-of-file states (required for hybrid GDN recurrent layers).
// - Golden base: first time a system turn (>= root_min tokens) is seen, an immutable node snapshot is saved
//   in-flight during prefill at exact position `at`, so all subsequent chats of that client share it.
// - Passive branch nodes: when a prompt diverges from an existing path at a turn boundary (>= split_min past
//   the deepest saved state), a shared branch node is saved in-flight.
// - Leaves: each active conversation owns one leaf file (ltrie_<ns>_leaf_*.bin) saved automatically before
//   another conversation evicts its slot (save-before-evict).
// - Node-aware LRU quota eviction: leaves evicted before nodes; a node's last_used inherits max(last_used)
//   of all conversations resuming from it. Uses prefix `ltrie_<ns>_` to coexist safely alongside Strata's
//   `trie_<ns>_` files in ~/.cache/llama-slots.
//

static constexpr uint32_t LLAMA_TRIE_KV_FOOTER_MAGIC = 0x564b5254; // "TRKV"

struct server_trie_kv_node_cut {
    int32_t     at = 0;
    std::string kind;     // "golden" or "branch"
    std::string filename; // ltrie_<ns>_node_<hash>.bin
};

struct server_trie_kv_slot_state {
    int32_t     id            = 0;
    bool        is_processing = false;
    int32_t     n_tokens      = 0;   // current slot.prompt.n_tokens()
    int32_t     r_live        = 0;   // exact reusable prefix length for incoming prompt via slot.prompt.get_reuse()
    int64_t     t_last_used   = 0;
    int32_t     n_common      = 0;   // tokens shared with the incoming prompt: the cached prompt of an idle slot, the prompt of the task of a processing slot
    int32_t     task_end      = -1;  // processing slot: last turn boundary of the prompt of its task
    int32_t     task_cut      = -1;  // processing slot: next node cut that its task did not save yet
};

struct server_trie_kv_plan {
    bool        applied       = false;
    int32_t     id_slot       = -1;
    int32_t     id_copy_slot  = -1;  // >= 0: copy_prompt_to from another idle slot in VRAM
    std::string evict_save_file;     // non-empty: save chosen slot here before overwriting
    std::string restore_file;        // non-empty: restore this file into chosen slot
    std::string owner_file;          // leaf filename assigned to this conversation
    bool        keep          = true;
    bool        has_media     = false;
    int32_t     r_live        = 0;
    int32_t     r_disk        = 0;
    int32_t     common        = 0;
    int32_t     branch_cut    = -1;
    double      trie_ms       = 0.0;
    std::vector<server_trie_kv_node_cut> node_cuts;
    std::vector<int32_t>                 extra_checkpoints;
};

// Radix tree over token IDs (exact port of Strata's Trie)
class server_kv_radix_trie {
public:
    struct node {
        std::vector<llama_token>                         edge;
        std::unordered_map<llama_token, std::unique_ptr<node>> kids;
        int32_t                                          depth = 0;
        std::vector<std::pair<std::string, int32_t>>     points; // (filename, resume_pos)
        std::vector<std::pair<std::string, int32_t>>     stops;  // (filename, end) of the files whose tokens stop at this node
        int32_t                                          max_end = 0; // largest end of the files at or below this node
    };

    server_kv_radix_trie();

    // `end` is a number of the file for diverge(), the largest one of each group is reported
    void insert(const std::vector<llama_token> & ids, const std::vector<int32_t> & points, const std::string & ref, int32_t end = 0);

    // Takes a file out again. `ids` are the tokens that insert() got for it.
    void remove(const std::vector<llama_token> & ids, const std::string & ref);

    // Returns (best_ref, best_pos, longest_common_prefix). Only considers resume points < max_pos.
    // With the same position, a node file wins, then the smaller name: the order of the insert() calls does not matter.
    std::tuple<std::string, int32_t, int32_t> match(const std::vector<llama_token> & ids, int32_t max_pos) const;

    // Appends the files in groups by the number of tokens that they share with ids: (shared tokens, largest end of the group)
    void diverge(const std::vector<llama_token> & ids, std::vector<std::pair<int32_t, int32_t>> & out) const;

    const node * get_root() const { return root.get(); }

private:
    std::unique_ptr<node> root;
};

class server_trie_kv {
public:
    struct file_entry {
        std::vector<llama_token> ids;
        std::vector<int32_t>     points;
        uint64_t                 size  = 0;
        int64_t                  mtime = 0;
        bool                     is_node = false;
        int32_t                  end   = 0; // file_end() of the entry
    };

    struct holder_state {
        std::string              owner;
        bool                     dirty   = false;
        int32_t                  end_pos = 0;
        std::vector<llama_token> tokens;
    };

    server_trie_kv(
        const std::string & folder,
        const std::string & ns,
        uint64_t            max_bytes,
        int32_t             min_gain,
        int32_t             split_min,
        int32_t             root_min,
        llama_token         turn_token,
        llama_token         tail_role,
        int32_t             n_slots);
    ~server_trie_kv();

    static std::string compute_namespace(const common_params & params);

    const std::string & get_folder() const { return folder; }
    const std::string & get_namespace() const { return ns; }
    const std::string & get_prefix() const { return prefix; }
    size_t              num_files() const { return files.size(); }

    std::string filepath_of(const std::string & filename) const { return folder + filename; }

    // Read the folder and bring the index up to date (reads ONLY token headers & 8-byte TRKV footers, never K/V bytes)
    void refresh();

    // Time between two reads of the folder that no change asked for (default 60 s, 0 = after every request)
    void set_rescan_ms(int64_t ms) { rescan_us = ms * 1000; }

    // Mark a file as invalid/corrupt so it is not offered again
    void mark_bad(const std::string & filename);

    // Plan slot assignment, save-before-evict, restore, and in-flight golden/branch node cuts.
    // For multimodal tasks (has_media = true), `ids` is the pure-text prefix before the first media chunk.
    server_trie_kv_plan plan(
        const std::vector<llama_token> &              ids,
        bool                                          keep,
        int32_t                                       requested_id_slot,
        const std::vector<server_trie_kv_slot_state> & slot_states,
        bool                                          has_media = false);

    // Notify after evict-save completed
    void on_evict_saved(int32_t id_slot, const std::string & filename, int32_t n_tokens, double ms, bool is_idle = false);

    // The server has a copy of the slot data and writes the file later: the slot needs no more save
    void on_evict_started(int32_t id_slot, const std::string & filename);

    // The file of on_evict_started() is written
    void on_evict_written(int32_t id_slot, const std::string & filename, int32_t n_tokens, double ms_copy, double ms_write);

    // the slot to save while the server is idle: the one that the next new conversation takes, when it holds an unsaved conversation
    // returns -1 when a slot is free to take
    int32_t idle_save_slot(const std::vector<server_trie_kv_slot_state> & slot_states) const;

    // Notify after restore succeeded
    void on_restored(int32_t id_slot, const std::string & filename);

    // Notify after an in-flight node (golden / branch) was saved at position `at`
    void on_node_saved(const server_trie_kv_node_cut & cut, double save_ms);

    // Notify when a slot finishes a task and becomes idle
    void on_task_finished(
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
        bool                                         has_media = false,
        const json &                                 extra     = json::object());

    // Notify if a slot's KV was externally cleared or overwritten (e.g. /slots/:id?action=erase or restore)
    void on_slot_reset_external(int32_t id_slot);

    // Return dirty leaf filename that must be saved before a non-trie task overwrites `id_slot` (or "")
    std::string pending_evict_file(int32_t id_slot) const;

    // Return the number of tokens of a file of the index (or 0)
    int32_t n_tokens_of(const std::string & filename) const;

    // Remove a file of the cache folder without a wait: to remove a large file takes time
    // the file gets a name that the index does not see, then a thread removes it
    void remove_later(const std::string & filepath);

    // Enforce disk quota (evicting LRU leaves before active nodes; never evicts `keep_set`)
    std::vector<std::string> enforce_quota(const std::unordered_set<std::string> & keep_set, bool dry_run = false);

    // Build JSON status + formatted tree for GET /trie-kv
    json to_json(const llama_vocab * vocab) const;

    // Helpers exposed for unit/integration verification
    int32_t boundary(const std::vector<llama_token> & ids, int32_t after = 0) const;
    int32_t first_turn(const std::vector<llama_token> & ids) const;
    int32_t file_end(const std::vector<llama_token> & ids, const std::vector<int32_t> & points, bool is_node = false) const;
    int32_t branch_point(
        const std::vector<llama_token> & ids,
        const std::vector<std::pair<const std::vector<llama_token> *, int32_t>> & paths) const;
    // The same for pairs of (tokens shared with ids, end of the other path). Sorts `shared`.
    int32_t branch_cut(const std::vector<llama_token> & ids, std::vector<std::pair<int32_t, int32_t>> & shared) const;
    std::vector<server_trie_kv_node_cut> compute_node_cuts(
        const std::vector<llama_token> & ids,
        int32_t                          start,
        int32_t                          r_node,
        int32_t                          branch,
        bool                             has_media = false) const;
    std::vector<int32_t> compute_extra_checkpoints(
        const std::vector<llama_token> & ids,
        int32_t                          start,
        bool                             has_media = false,
        int32_t                          ckpt_step = 8192) const;

    // Append TRKV resume-points footer to a saved .bin slot file
    static bool write_points_footer(const std::string & filepath, const std::vector<int32_t> & points);

    // Read token IDs and resume points from a .bin slot file without reading its K/V payload
    static bool read_file_points(
        const std::string &        filepath,
        std::vector<llama_token> & ids_out,
        std::vector<int32_t> &     points_out);

private:
    std::string folder;
    std::string ns;
    std::string prefix;
    std::string state_path;
    std::string decisions_path;

    uint64_t    max_bytes = 0;
    int32_t     min_gain  = 2048;
    int32_t     split_min = 2048;
    int32_t     root_min  = 2048;
    llama_token turn_token = -1;
    llama_token tail_role  = -1;

    // The index of the folder
    std::map<std::string, file_entry>    files;
    server_kv_radix_trie                 trie;      // the files that are not bad
    server_kv_radix_trie                 node_trie; // the nodes among them
    struct other_file {
        int64_t     mtime = 0;
        std::string name;
        uint64_t    size = 0;
    };
    std::vector<other_file>              others;    // snapshots of other model versions (ltrie_<other_ns>_*.bin), oldest first
    int64_t                              dir_mtime = -2; // time stamp of the folder at the last read of it
    int64_t                              t_scan_us = 0;
    int64_t                              rescan_us = 60 * 1000 * 1000;

    std::unordered_map<std::string, double> used;
    bool                                 state_dirty = false; // `used` has times that the state file does not have
    int64_t                              t_state_us  = 0;
    std::unordered_set<std::string>      bad;
    std::unordered_set<std::string>      unkept;
    std::vector<holder_state>            holders;
    std::deque<std::pair<std::vector<llama_token>, int32_t>> recent;

    uint64_t stat_hits          = 0;
    uint64_t stat_restores      = 0;
    uint64_t stat_evict_saves   = 0;
    uint64_t stat_nodes_created = 0;
    uint64_t stat_forks         = 0;

    // removes the files of remove_later()
    struct reaper_t {
        std::thread             thread;
        std::mutex              mutex;
        std::condition_variable cv;
        std::deque<std::string> paths;
        bool                    stop = false;
    };
    std::unique_ptr<reaper_t> reaper;
    uint64_t                  n_trash = 0;

    void reap(const std::string & filepath);
    void touch(const std::string & name);
    void load_state();
    void save_state();
    int64_t folder_mtime() const;
    void sync();
    void index_add(const std::string & name, file_entry && fe);
    void index_remove(const std::string & name);
    void log_decision(const json & rec) const;
    std::map<std::string, double> compute_last_used() const;
    std::string make_node_filename(const llama_token * data, size_t n) const;
    std::string make_leaf_filename() const;
};
