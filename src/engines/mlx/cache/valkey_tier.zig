//! Remote Valkey/Redis prefix-cache tier over RESP2: off-GPU-thread restores under hard wall-clock deadlines and async background exports.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const env = @import("../../../env.zig");
const crt = @import("../../../sdk/util/crt.zig");
const os_mutex = @import("../../../sdk/util/os_mutex.zig");
const log = @import("../../../sdk/util/log.zig");
const valkey_url = @import("../../../sdk/util/valkey_url.zig");
const kv_quant = @import("../../../sdk/blocks/attention/kv_quant.zig");
const prefill_chunk = @import("../admission/prefill_chunk.zig");
const budget = @import("budget.zig");
const pack_identity = @import("pack_identity.zig");
const peer_transfer = @import("peer_transfer.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const requests = @import("../../../host/gpu_thread/requests.zig");
const HotCacheDigest = @import("../../../host/gpu_thread/scheduler.zig").HotCacheDigest;
const Metrics = @import("../../../host/metrics/metrics.zig").Metrics;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;

const is_windows = builtin.os.tag == .windows;
const is_macos = builtin.os.tag == .macos;
const is_linux = builtin.os.tag == .linux;

pub const MIN_REMOTE_TOKENS: usize = 256;
pub const CHUNK_BYTES: usize = 256 * 1024 * 1024;
const MAX_CHUNKS: usize = 32;
const MAX_HKEYS_ITEMS: usize = 4096;
const MAX_HKEYS_BYTES: usize = 256 * 1024;
const MAX_QUEUED_JOBS: usize = 8;
const MAX_QUEUED_BYTES: usize = 4 * 1024 * 1024 * 1024;
const MIN_EXPORT_HEADROOM_BYTES: usize = 4096;
const META_DEADLINE_MS: i64 = 1_000;
const BLOB_DEADLINE_MS: i64 = 8_000;
const STORE_DEADLINE_MS: i64 = 15_000;
const FETCH_TOTAL_DEADLINE_MS: i64 = 30_000;
const COOLDOWN_MS: i64 = 5_000;

pub fn minExportDelta(n: usize) usize {
    return @max(MIN_REMOTE_TOKENS, n / 32);
}

fn chunkDeadlineMs(base_ms: i64, bytes: usize) i64 {
    return base_ms + @as(i64, @intCast(bytes / (32 * 1024)));
}

pub const Namespace = struct {
    hi: u64,
    lo: u64,

    pub fn compute(
        layout_key: u64,
        pack_id: u64,
        settings: u64,
        variant: u64,
        has_tools: bool,
        quant: kv_quant.KVQuantConfig,
    ) Namespace {
        var h1 = std.hash.Wyhash.init(0x7661_6c6b_6579_6869);
        var h2 = std.hash.Wyhash.init(0x7661_6c6b_6579_6c6f);
        const fields = .{
            layout_key,
            pack_id,
            settings,
            variant,
            has_tools,
            @backingInt(quant.scheme),
            quant.bits,
            quant.group_size,
        };
        std.hash.autoHash(&h1, fields);
        std.hash.autoHash(&h2, fields);
        std.hash.autoHash(&h1, build_options.wire_id);
        std.hash.autoHash(&h2, build_options.wire_id);
        h1.update(build_options.version);
        h2.update(build_options.version);
        return .{ .hi = h1.final(), .lo = h2.final() };
    }
};

pub fn anchorHash(ids: []const u32) u64 {
    std.debug.assert(ids.len >= MIN_REMOTE_TOKENS);
    return std.hash.Wyhash.hash(0x616e_6368_6f72_3235, std.mem.sliceAsBytes(ids[0..MIN_REMOTE_TOKENS]));
}

pub fn prefixHash(ids: []const u32) u64 {
    return prefix_cache_mod.HotPrefixCache.prefixContentHash(ids);
}

pub fn formatIndexKey(buf: []u8, key_ns: []const u8, ns: Namespace, anchor: u64) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}:kv:v1:idx:{x:0>16}{x:0>16}:{x:0>16}", .{ key_ns, ns.hi, ns.lo, anchor });
}

pub fn formatIndexField(buf: []u8, n: usize, hash: u64) ![]const u8 {
    return std.fmt.bufPrint(buf, "{d}:{x:0>16}", .{ n, hash });
}

pub fn formatBlobKey(buf: []u8, key_ns: []const u8, ns: Namespace, n: usize, hash: u64) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}:kv:v1:blob:{x:0>16}{x:0>16}:{d}:{x:0>16}", .{ key_ns, ns.hi, ns.lo, n, hash });
}

pub fn formatChunkKey(buf: []u8, key_ns: []const u8, ns: Namespace, n: usize, hash: u64, chunk_idx: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}:kv:v1:blob:{x:0>16}{x:0>16}:{d}:{x:0>16}:{d}", .{ key_ns, ns.hi, ns.lo, n, hash, chunk_idx });
}

pub const Candidate = struct {
    n: usize,
    hash: u64,
    chunks: usize = 1,
    total_bytes: usize = 0,
};

fn isAllDigits(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

fn isAllHex(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

pub fn parseIndexField(field: []const u8) ?Candidate {
    const colon = std.mem.indexOfScalar(u8, field, ':') orelse return null;
    if (colon == 0 or field.len - colon - 1 != 16) return null;
    if (!isAllDigits(field[0..colon]) or !isAllHex(field[colon + 1 ..])) return null;
    const n = std.fmt.parseInt(usize, field[0..colon], 10) catch return null;
    const hash = std.fmt.parseInt(u64, field[colon + 1 ..], 16) catch return null;
    return .{ .n = n, .hash = hash };
}

pub fn parseIndexValueFor(val: []const u8, chunk_bytes: usize) ?struct { chunks: usize, total_bytes: usize } {
    if (std.mem.eql(u8, val, "1")) return .{ .chunks = 1, .total_bytes = 0 };
    const colon = std.mem.indexOfScalar(u8, val, ':') orelse return null;
    if (colon == 0 or colon + 1 >= val.len) return null;
    if (!isAllDigits(val[0..colon]) or !isAllDigits(val[colon + 1 ..])) return null;
    const chunks = std.fmt.parseInt(usize, val[0..colon], 10) catch return null;
    const total_bytes = std.fmt.parseInt(usize, val[colon + 1 ..], 10) catch return null;
    if (chunks < 2 or chunks > MAX_CHUNKS or total_bytes == 0 or total_bytes > MAX_QUEUED_BYTES) return null;
    if (total_bytes > chunks *| chunk_bytes) return null;
    return .{ .chunks = chunks, .total_bytes = total_bytes };
}

pub fn parseIndexValue(val: []const u8) ?struct { chunks: usize, total_bytes: usize } {
    return parseIndexValueFor(val, CHUNK_BYTES);
}

pub fn rankIndexPairsFor(
    allocator: std.mem.Allocator,
    pairs: []const []const u8,
    max_prefix: usize,
    local_best: usize,
    chunk_bytes: usize,
) ![]Candidate {
    var list: std.ArrayList(Candidate) = .empty;
    errdefer list.deinit(allocator);
    var i: usize = 0;
    while (i + 1 < pairs.len) : (i += 2) {
        var c = parseIndexField(pairs[i]) orelse continue;
        const meta = parseIndexValueFor(pairs[i + 1], chunk_bytes) orelse continue;
        c.chunks = meta.chunks;
        c.total_bytes = meta.total_bytes;
        if (c.n >= MIN_REMOTE_TOKENS and c.n <= max_prefix and c.n > local_best) {
            try list.append(allocator, c);
        }
    }
    std.mem.sort(Candidate, list.items, {}, struct {
        fn desc(_: void, a: Candidate, b: Candidate) bool {
            return if (a.n != b.n) a.n > b.n else a.hash > b.hash;
        }
    }.desc);
    return list.toOwnedSlice(allocator);
}

pub fn rankIndexPairs(
    allocator: std.mem.Allocator,
    pairs: []const []const u8,
    max_prefix: usize,
    local_best: usize,
) ![]Candidate {
    return rankIndexPairsFor(allocator, pairs, max_prefix, local_best, CHUNK_BYTES);
}

const fd_t = if (is_windows) c_int else std.c.fd_t;

fn setNonblock(fd: fd_t) !void {
    if (comptime is_windows) return error.UnsupportedPlatform;
    const nonblock: c_int = @bitCast(std.c.O{ .NONBLOCK = true });
    const flags = std.c.fcntl(fd, std.c.F.GETFL);
    if (flags < 0 or std.c.fcntl(fd, std.c.F.SETFL, flags | nonblock) < 0) {
        return error.ConnectFailed;
    }
}

fn waitFd(fd: fd_t, events: i16, deadline_ms: i64) !void {
    if (comptime is_windows) return error.NotConnected;
    const rem = deadline_ms - crt.monotonicMs();
    if (rem <= 0) return error.TimedOut;
    var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
    const timeout: i32 = @intCast(@min(rem, std.math.maxInt(i32)));
    const ready = std.posix.poll(&fds, timeout) catch return error.ReadFailed;
    if (ready == 0) return error.TimedOut;
    if (fds[0].revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL) != 0) {
        return error.ReadFailed;
    }
}

const RespConn = struct {
    fd: fd_t = -1,
    rx_buf: [16 * 1024]u8 = undefined,
    rx_start: usize = 0,
    rx_end: usize = 0,

    fn close(self: *RespConn) void {
        if (comptime !is_windows) {
            if (self.fd >= 0) {
                _ = std.c.close(self.fd);
            }
        }
        self.* = .{};
    }

    fn isOpen(self: *const RespConn) bool {
        return if (comptime is_windows) false else self.fd >= 0;
    }

    fn writeAll(self: *RespConn, data: []const u8, deadline_ms: i64) !void {
        if (comptime is_windows) return error.NotConnected;
        if (self.fd < 0) return error.NotConnected;
        const flags: u32 = if (comptime is_linux) std.posix.MSG.NOSIGNAL else 0;
        var off: usize = 0;
        while (off < data.len) {
            if (crt.monotonicMs() >= deadline_ms) return error.TimedOut;
            const n = std.c.send(self.fd, data.ptr + off, data.len - off, flags);
            if (n > 0) {
                off += @intCast(n);
            } else if (n < 0 and std.c._errno().* == @backingInt(std.c.E.INTR)) {
                continue;
            } else if (n < 0 and std.c._errno().* == @backingInt(std.c.E.AGAIN)) {
                try waitFd(self.fd, std.posix.POLL.OUT, deadline_ms);
            } else {
                return error.WriteFailed;
            }
        }
    }

    fn readChunk(self: *RespConn, dest: []u8, deadline_ms: i64) !usize {
        if (comptime is_windows) return error.NotConnected;
        if (self.fd < 0) return error.NotConnected;
        while (true) {
            if (crt.monotonicMs() >= deadline_ms) return error.TimedOut;
            const n = std.c.read(self.fd, dest.ptr, dest.len);
            if (n > 0) return @intCast(n);
            if (n == 0) return error.EndOfStream;
            const eno = std.c._errno().*;
            if (eno == @backingInt(std.c.E.INTR)) continue;
            if (eno != @backingInt(std.c.E.AGAIN)) return error.ReadFailed;
            try waitFd(self.fd, std.posix.POLL.IN, deadline_ms);
        }
    }

    fn readByte(self: *RespConn, deadline_ms: i64) !u8 {
        if (self.rx_start >= self.rx_end) {
            self.rx_start = 0;
            self.rx_end = try self.readChunk(&self.rx_buf, deadline_ms);
        }
        defer self.rx_start += 1;
        return self.rx_buf[self.rx_start];
    }

    fn readExact(self: *RespConn, dest: []u8, deadline_ms: i64) !void {
        var off: usize = @min(self.rx_end - self.rx_start, dest.len);
        if (off > 0) {
            @memcpy(dest[0..off], self.rx_buf[self.rx_start .. self.rx_start + off]);
            self.rx_start += off;
        }
        while (off < dest.len) {
            off += try self.readChunk(dest[off..], deadline_ms);
        }
    }

    fn readLine(self: *RespConn, line_buf: []u8, deadline_ms: i64) ![]const u8 {
        for (0..line_buf.len) |len| {
            const b = try self.readByte(deadline_ms);
            if (b == '\r') {
                if ((try self.readByte(deadline_ms)) != '\n') return error.BadRespFrame;
                return line_buf[0..len];
            }
            line_buf[len] = b;
        }
        return error.RespLineTooLong;
    }

    fn expectSimpleOk(self: *RespConn, deadline_ms: i64) !void {
        var buf: [256]u8 = undefined;
        const line = try self.readLine(&buf, deadline_ms);
        if (line.len == 0) return error.BadRespFrame;
        if (line[0] == '-') return error.RespServerError;
        if (!std.mem.eql(u8, line, "+OK")) return error.RespError;
    }

    fn readInteger(self: *RespConn, deadline_ms: i64) !i64 {
        var buf: [128]u8 = undefined;
        const line = try self.readLine(&buf, deadline_ms);
        if (line.len == 0) return error.BadRespFrame;
        if (line[0] == '-') return error.RespServerError;
        if (line.len < 2 or line[0] != ':') return error.RespError;
        return std.fmt.parseInt(i64, line[1..], 10) catch error.BadRespFrame;
    }

    fn readBulkAlloc(self: *RespConn, allocator: std.mem.Allocator, max_bytes: usize, deadline_ms: i64) !?[]u8 {
        var buf: [128]u8 = undefined;
        const line = try self.readLine(&buf, deadline_ms);
        if (line.len == 0) return error.BadRespFrame;
        if (line[0] == '-') return error.RespServerError;
        if (line.len < 2 or line[0] != '$') return error.RespError;
        const n_signed = std.fmt.parseInt(i64, line[1..], 10) catch return error.BadRespFrame;
        if (n_signed == -1) return null;
        if (n_signed < -1) return error.BadRespFrame;
        const n = std.math.cast(usize, n_signed) orelse return error.RespTooLarge;
        if (n > max_bytes) return error.RespTooLarge;
        const out = try allocator.alloc(u8, n);
        errdefer allocator.free(out);
        try self.readExact(out, deadline_ms);
        var crlf: [2]u8 = undefined;
        try self.readExact(&crlf, deadline_ms);
        if (crlf[0] != '\r' or crlf[1] != '\n') return error.BadRespFrame;
        return out;
    }

    fn readBulkArrayAllocMode(
        self: *RespConn,
        allocator: std.mem.Allocator,
        max_items: usize,
        max_total_bytes: usize,
        deadline_ms: i64,
        require_non_null_pairs: bool,
    ) ![][]u8 {
        var buf: [128]u8 = undefined;
        const line = try self.readLine(&buf, deadline_ms);
        if (line.len == 0) return error.BadRespFrame;
        if (line[0] == '-') return error.RespServerError;
        if (line.len < 2 or line[0] != '*') return error.RespError;
        const count_signed = std.fmt.parseInt(i64, line[1..], 10) catch return error.BadRespFrame;
        if (count_signed == -1) return allocator.alloc([]u8, 0);
        if (count_signed < -1) return error.BadRespFrame;
        if (count_signed == 0) return allocator.alloc([]u8, 0);
        const count = std.math.cast(usize, count_signed) orelse return error.RespTooLarge;
        if (count > max_items) return error.RespTooLarge;
        if (require_non_null_pairs and (count & 1) != 0) return error.BadRespFrame;
        var items: std.ArrayList([]u8) = .empty;
        errdefer {
            for (items.items) |it| allocator.free(it);
            items.deinit(allocator);
        }
        var total: usize = 0;
        for (0..count) |_| {
            const maybe_s = try self.readBulkAlloc(allocator, max_total_bytes -| total, deadline_ms);
            const s = maybe_s orelse {
                if (require_non_null_pairs) return error.BadRespFrame;
                continue;
            };
            total += s.len;
            try items.append(allocator, s);
        }
        return items.toOwnedSlice(allocator);
    }

    fn readBulkArrayAlloc(
        self: *RespConn,
        allocator: std.mem.Allocator,
        max_items: usize,
        max_total_bytes: usize,
        deadline_ms: i64,
    ) ![][]u8 {
        return self.readBulkArrayAllocMode(allocator, max_items, max_total_bytes, deadline_ms, false);
    }
};

pub fn writeRespCommand(buf: []u8, args: []const []const u8) ![]const u8 {
    var stream = std.Io.Writer.fixed(buf);
    try stream.print("*{d}\r\n", .{args.len});
    for (args) |a| {
        try stream.print("${d}\r\n{s}\r\n", .{ a.len, a });
    }
    return stream.buffered();
}

const PosixDial = struct {
    fn sockaddr(sa: *const std.posix.sockaddr, sa_len: std.posix.socklen_t, deadline_ms: i64) !fd_t {
        if (crt.monotonicMs() >= deadline_ms) return error.TimedOut;
        const fd = std.c.socket(@intCast(sa.family), std.posix.SOCK.STREAM, 0);
        if (fd < 0) return error.ConnectFailed;
        errdefer _ = std.c.close(fd);
        _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
        const one: c_int = 1;
        if (comptime is_macos) {
            std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.c.SO.NOSIGPIPE, std.mem.asBytes(&one)) catch {};
        }
        std.posix.setsockopt(fd, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, std.mem.asBytes(&one)) catch {};
        try setNonblock(fd);
        if (std.c.connect(fd, sa, sa_len) != 0) {
            if (std.c._errno().* != @backingInt(std.c.E.INPROGRESS)) return error.ConnectFailed;
            try waitFd(fd, std.posix.POLL.OUT, deadline_ms);
            var so_err: c_int = 0;
            var so_len: std.posix.socklen_t = @sizeOf(c_int);
            if (std.c.getsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.ERROR, &so_err, &so_len) != 0 or so_err != 0) {
                return error.ConnectFailed;
            }
        }
        return fd;
    }
};

fn dialEndpoint(ep: valkey_url.Endpoint, env_password: ?[]const u8, deadline_ms: i64) !RespConn {
    if (comptime is_windows) return error.UnsupportedPlatform;
    var host_z: [256]u8 = undefined;
    if (ep.host.len >= host_z.len) return error.HostTooLong;
    @memcpy(host_z[0..ep.host.len], ep.host);
    host_z[ep.host.len] = 0;

    var port_z: [16]u8 = undefined;
    const port_slice = try std.fmt.bufPrint(&port_z, "{d}", .{ep.port});
    port_z[port_slice.len] = 0;

    var hints: std.c.addrinfo = std.mem.zeroes(std.c.addrinfo);
    hints.family = std.posix.AF.UNSPEC;
    hints.socktype = std.posix.SOCK.STREAM;
    var res: ?*std.c.addrinfo = null;
    const rc = std.c.getaddrinfo(@ptrCast(&host_z), @ptrCast(&port_z), &hints, &res);
    if (rc != @as(std.c.EAI, @fromBackingInt(@intCast(0))) or res == null) return error.ResolveFailed;
    defer std.c.freeaddrinfo(res.?);

    var conn: RespConn = .{};
    var cur = res;
    while (cur) |ai| : (cur = ai.next) {
        if (ai.addr) |addr| {
            conn.fd = PosixDial.sockaddr(@ptrCast(addr), ai.addrlen, deadline_ms) catch continue;
            break;
        }
    }
    if (!conn.isOpen()) return error.ConnectFailed;
    errdefer conn.close();

    if (ep.password orelse env_password) |secret| {
        if (secret.len > 0) {
            var cmd_buf: [2048]u8 = undefined;
            const auth_cmd = if (ep.user) |u|
                try writeRespCommand(&cmd_buf, &.{ "AUTH", u, secret })
            else
                try writeRespCommand(&cmd_buf, &.{ "AUTH", secret });
            try conn.writeAll(auth_cmd, deadline_ms);
            try conn.expectSimpleOk(deadline_ms);
        }
    }
    return conn;
}

const ExportJob = struct {
    ns: Namespace,
    anchor: u64,
    n: usize,
    hash: u64,
    bytes: []u8,
};

pub const FetchedSnapshot = struct {
    n: usize,
    hash: u64,
    bytes: []u8,
};

const ExportedKey = struct {
    ns: Namespace = .{ .hi = 0, .lo = 0 },
    n: usize = 0,
    hash: u64 = 0,
};

pub fn modelMetaForLoad(entry: *const LoadedModel) ?LoadedModel.RemoteCacheMeta {
    const hc = entry.prefix_cache orelse return null;
    if (!hc.ram_enabled or hc.max_entries == 0) return null;
    const xfm = entry.transformer orelse return null;
    const cfg = entry.config orelse return null;
    if (@import("../plugin/driver.zig").tensorPeer(xfm) != null) return null;
    const module_owned = prefix_cache_mod.ModuleBinding.init(xfm) != null;
    if (hc.qsa_history_required and !module_owned) return null;
    return .{
        .layout_key = peer_transfer.modelLayoutKey(cfg, xfm),
        .settings_key = peer_transfer.modelSettingsKey(entry, cfg, xfm),
        .module_owned = module_owned,
    };
}

pub fn localBestFromDigests(
    digests: []const HotCacheDigest,
    prompt_ids: []const u32,
    variant: u64,
    has_tools: bool,
    quant: kv_quant.KVQuantConfig,
) usize {
    var best: usize = 0;
    for (digests) |d| {
        if (d.prefix_hash == 0 or d.restorable_len < MIN_REMOTE_TOKENS) continue;
        if (d.restorable_len > prompt_ids.len) continue;
        if (d.variant != variant or d.has_tools != has_tools) continue;
        if (!std.meta.eql(d.quant, quant)) continue;
        if (prefixHash(prompt_ids[0..d.restorable_len]) == d.prefix_hash) {
            best = @max(best, d.restorable_len);
        }
    }
    return best;
}

fn slotBasicEligible(slot: *const Slot) bool {
    return !slot.skip_prefix_cache and
        slot.media.len == 0 and
        slot.mrope_pos == null and
        slot.vision_embeddings == null;
}

fn slotNamespace(sch: *const Scheduler, slot: *const Slot) ?Namespace {
    const meta = slot.model.remote_cache_meta orelse return null;
    if (!meta.module_owned and slot.cache_variant != 0) return null;
    const cfg = slot.model.config orelse return null;
    const local_quant = cfg.kv_quant_override orelse sch.kv_quant_config;
    if (!std.meta.eql(slot.cache.config, local_quant)) return null;
    return switch (pack_identity.status(slot.model.pack_identity)) {
        .ready => |id| Namespace.compute(
            meta.layout_key,
            id,
            meta.settings_key,
            slot.cache_variant,
            slot.has_tools,
            slot.cache.config,
        ),
        .pending, .unsupported => null,
    };
}

fn publishedLocalBest(sch: *Scheduler, slot: *const Slot) usize {
    sch.digest_mu.lockUncancelable(sch.io);
    defer sch.digest_mu.unlock(sch.io);
    if (sch.hot_cache_digests.len == 0 or sch.digest_cache != slot.model.prefix_cache) {
        return 0;
    }
    return localBestFromDigests(
        sch.hot_cache_digests,
        slot.full_prompt,
        slot.cache_variant,
        slot.has_tools,
        slot.cache.config,
    );
}

pub const LiveGauges = struct {
    enabled: u64 = 0,
    healthy: u64 = 0,
    staged_bytes: u64 = 0,
};

var live_tiers: std.atomic.Value(u32) = .init(0);
var live_staged_bytes: std.atomic.Value(u64) = .init(0);
var live_cooldown_until_ms: std.atomic.Value(i64) = .init(0);

pub fn liveGauges() LiveGauges {
    const enabled = live_tiers.load(.acquire);
    if (enabled == 0) return .{};
    const until = live_cooldown_until_ms.load(.acquire);
    const healthy: u64 = if (until != 0 and crt.monotonicMs() < until) 0 else 1;
    return .{
        .enabled = 1,
        .healthy = healthy,
        .staged_bytes = live_staged_bytes.load(.acquire),
    };
}

pub const ValkeyTier = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    cfg_arena: ?std.heap.ArenaAllocator = null,
    key_namespace: []const u8,
    env_password: ?[]u8 = null,
    endpoint: valkey_url.Endpoint,
    chunk_bytes: usize = CHUNK_BYTES,
    metrics: ?*Metrics = null,
    cooldown_until_ms: std.atomic.Value(i64) = .init(0),
    staged_bytes: std.atomic.Value(u64) = .init(0),
    exported_mu: os_mutex.Mutex = .{},
    exported_ring: [256]ExportedKey = @splat(.{}),
    exported_cap: usize = 64,
    exported_at: usize = 0,
    skip_mu: os_mutex.Mutex = .{},
    skip_ring: [64]ExportedKey = @splat(.{}),
    skip_at: usize = 0,
    in_flight: ?ExportedKey = null,
    queue_mu: std.Io.Mutex = .init,
    queue_cond: std.Io.Condition = .init,
    queue: std.ArrayList(ExportJob) = .empty,
    queued_bytes: usize = 0,
    stop: bool = false,
    writer_thread: ?std.Thread = null,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        raw_endpoint: []const u8,
        explicit_namespace: []const u8,
        cache_capacity: usize,
        metrics: ?*Metrics,
    ) !?*ValkeyTier {
        if (comptime is_windows) return null;
        if (raw_endpoint.len == 0) return null;
        if ((try valkey_url.parse(raw_endpoint)) == null) return null;
        const chosen_ns = if (explicit_namespace.len > 0)
            try valkey_url.validateNamespace(explicit_namespace)
        else
            valkey_url.default_namespace;

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const ca = arena.allocator();
        const ep = (try valkey_url.parse(try ca.dupe(u8, raw_endpoint))).?;
        const ns_copy = try ca.dupe(u8, chosen_ns);
        const env_pw: ?[]u8 = if (env.span(.MLX_SERVE_VALKEY_PASSWORD)) |pw|
            if (pw.len > 0) try ca.dupe(u8, pw) else null
        else
            null;

        const self = try allocator.create(ValkeyTier);
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .cfg_arena = arena,
            .key_namespace = ns_copy,
            .env_password = env_pw,
            .endpoint = ep,
            .metrics = metrics,
            .exported_cap = @max(1, @min(cache_capacity *| 2, 256)),
        };
        self.writer_thread = try std.Thread.spawn(.{}, writerMain, .{self});
        _ = live_tiers.fetchAdd(1, .acq_rel);
        log.info(
            "[valkey-cache] remote prefix tier armed: host={s}:{d} ns={s}\n",
            .{ ep.host, ep.port, ns_copy },
        );
        return self;
    }

    pub fn deinit(self: *ValkeyTier) void {
        self.queue_mu.lockUncancelable(self.io);
        self.stop = true;
        self.queue_cond.broadcast(self.io);
        self.queue_mu.unlock(self.io);
        if (self.writer_thread) |t| t.join();
        for (self.queue.items) |job| {
            _ = self.staged_bytes.fetchSub(@intCast(job.bytes.len), .acq_rel);
            _ = live_staged_bytes.fetchSub(@intCast(job.bytes.len), .acq_rel);
            self.allocator.free(job.bytes);
        }
        self.queue.deinit(self.allocator);
        if (self.env_password) |pw| @memset(pw, 0);
        if (self.cfg_arena) |*ca| ca.deinit();
        if (live_tiers.fetchSub(1, .acq_rel) == 1) {
            live_cooldown_until_ms.store(0, .release);
        }
        self.allocator.destroy(self);
    }

    pub fn stagedBytes(self: *const ValkeyTier) u64 {
        return self.staged_bytes.load(.acquire);
    }

    fn inCooldown(self: *const ValkeyTier) bool {
        const until = self.cooldown_until_ms.load(.acquire);
        return until != 0 and crt.monotonicMs() < until;
    }

    fn tripCooldown(self: *ValkeyTier, reason: []const u8) void {
        if (self.metrics) |m| m.valkey_cache_errors_total.inc();
        const now = crt.monotonicMs();
        const until = now + COOLDOWN_MS;
        live_cooldown_until_ms.store(until, .release);
        const prev = self.cooldown_until_ms.swap(until, .acq_rel);
        if (now >= prev) {
            log.warn(
                "[valkey-cache] {s}:{d} unreachable ({s}); backing off {d} ms\n",
                .{ self.endpoint.host, self.endpoint.port, reason, COOLDOWN_MS },
            );
        }
    }

    fn reserveStaged(self: *ValkeyTier, bytes: usize) bool {
        const add: u64 = @intCast(bytes);
        const cap: u64 = MAX_QUEUED_BYTES;
        var cur = live_staged_bytes.load(.acquire);
        while (true) {
            if (add > cap or cur > cap - add) return false;
            if (live_staged_bytes.cmpxchgWeak(cur, cur + add, .acq_rel, .acquire)) |actual| {
                cur = actual;
            } else {
                _ = self.staged_bytes.fetchAdd(add, .acq_rel);
                return true;
            }
        }
    }

    fn releaseStaged(self: *ValkeyTier, bytes: usize) void {
        const sub: u64 = @intCast(bytes);
        _ = self.staged_bytes.fetchSub(sub, .acq_rel);
        _ = live_staged_bytes.fetchSub(sub, .acq_rel);
    }

    fn markSkipped(self: *ValkeyTier, ns: Namespace, n: usize, hash: u64) void {
        self.skip_mu.lock();
        defer self.skip_mu.unlock();
        for (self.skip_ring) |e| {
            if (e.ns.hi == ns.hi and e.ns.lo == ns.lo and e.n == n and e.hash == hash) return;
        }
        self.skip_ring[self.skip_at] = .{ .ns = ns, .n = n, .hash = hash };
        self.skip_at = (self.skip_at + 1) % self.skip_ring.len;
    }

    fn isSkipped(self: *ValkeyTier, ns: Namespace, n: usize, hash: u64) bool {
        self.skip_mu.lock();
        defer self.skip_mu.unlock();
        for (self.skip_ring) |e| {
            if (e.ns.hi == ns.hi and e.ns.lo == ns.lo and e.n == n and e.hash == hash) return true;
        }
        return false;
    }

    fn coversSlice(e: ExportedKey, ns: Namespace, ids: []const u32) bool {
        return e.ns.hi == ns.hi and
            e.ns.lo == ns.lo and
            e.n > 0 and
            e.n <= ids.len and
            ids.len - e.n < minExportDelta(e.n) and
            e.hash == prefixHash(ids[0..e.n]);
    }

    fn markExported(self: *ValkeyTier, ns: Namespace, n: usize, hash: u64) void {
        if (n < MIN_REMOTE_TOKENS) return;
        self.exported_mu.lock();
        defer self.exported_mu.unlock();
        for (self.exported_ring[0..self.exported_cap], 0..) |e, i| {
            if (e.ns.hi == ns.hi and e.ns.lo == ns.lo and e.n == n and e.hash == hash) {
                const prev = (self.exported_at + self.exported_cap - 1) % self.exported_cap;
                if (i != prev) std.mem.swap(ExportedKey, &self.exported_ring[i], &self.exported_ring[prev]);
                return;
            }
        }
        self.exported_ring[self.exported_at] = .{ .ns = ns, .n = n, .hash = hash };
        self.exported_at = (self.exported_at + 1) % self.exported_cap;
    }

    fn coveredByExported(self: *ValkeyTier, ns: Namespace, ids: []const u32) bool {
        self.queue_mu.lockUncancelable(self.io);
        if (self.in_flight) |inf| {
            if (coversSlice(inf, ns, ids)) {
                self.queue_mu.unlock(self.io);
                return true;
            }
        }
        for (self.queue.items) |job| {
            if (coversSlice(.{ .ns = job.ns, .n = job.n, .hash = job.hash }, ns, ids)) {
                self.queue_mu.unlock(self.io);
                return true;
            }
        }
        self.queue_mu.unlock(self.io);

        self.exported_mu.lock();
        defer self.exported_mu.unlock();
        for (self.exported_ring[0..self.exported_cap], 0..) |e, i| {
            if (coversSlice(e, ns, ids)) {
                const prev = (self.exported_at + self.exported_cap - 1) % self.exported_cap;
                if (i != prev) std.mem.swap(ExportedKey, &self.exported_ring[i], &self.exported_ring[prev]);
                return true;
            }
        }
        return false;
    }

    fn unlinkKeysBestEffort(self: *ValkeyTier, conn: *RespConn, ns: Namespace, n: usize, hash: u64, n_chunks: usize) void {
        if (!conn.isOpen()) return;
        var key_buf: [280]u8 = undefined;
        var cmd_buf: [512]u8 = undefined;
        const dl = crt.monotonicMs() + META_DEADLINE_MS;
        for (0..n_chunks) |ci| {
            const k = (if (n_chunks == 1)
                formatBlobKey(&key_buf, self.key_namespace, ns, n, hash)
            else
                formatChunkKey(&key_buf, self.key_namespace, ns, n, hash, ci)) catch continue;
            const cmd = writeRespCommand(&cmd_buf, &.{ "UNLINK", k }) catch continue;
            conn.writeAll(cmd, dl) catch return;
            _ = conn.readInteger(dl) catch return;
        }
    }

    fn refreshTtlBestEffort(self: *ValkeyTier, conn: *RespConn, idx_key: []const u8, ns: Namespace, c: Candidate) void {
        if (self.endpoint.ttl_secs == 0 or !conn.isOpen()) return;
        var ttl_buf: [16]u8 = undefined;
        var key_buf: [280]u8 = undefined;
        var cmd_buf: [512]u8 = undefined;
        const ttl_str = std.fmt.bufPrint(&ttl_buf, "{d}", .{self.endpoint.ttl_secs}) catch return;
        const dl = crt.monotonicMs() + META_DEADLINE_MS;
        const idx_cmd = writeRespCommand(&cmd_buf, &.{ "EXPIRE", idx_key, ttl_str }) catch return;
        conn.writeAll(idx_cmd, dl) catch return;
        _ = conn.readInteger(dl) catch return;
        for (0..c.chunks) |ci| {
            const k = (if (c.chunks == 1)
                formatBlobKey(&key_buf, self.key_namespace, ns, c.n, c.hash)
            else
                formatChunkKey(&key_buf, self.key_namespace, ns, c.n, c.hash, ci)) catch continue;
            const cmd = writeRespCommand(&cmd_buf, &.{ "EXPIRE", k, ttl_str }) catch continue;
            conn.writeAll(cmd, dl) catch return;
            _ = conn.readInteger(dl) catch return;
        }
    }

    fn fetchChunked(
        self: *ValkeyTier,
        conn: *RespConn,
        allocator: std.mem.Allocator,
        ns: Namespace,
        c: Candidate,
        overall_dl: i64,
    ) !?[]u8 {
        if (c.total_bytes > c.chunks *| self.chunk_bytes) return null;
        if (!self.reserveStaged(c.total_bytes)) return null;
        errdefer self.releaseStaged(c.total_bytes);

        var cmd_buf: [512]u8 = undefined;
        var chunk_key_buf: [280]u8 = undefined;
        const out = try allocator.alloc(u8, c.total_bytes);
        errdefer allocator.free(out);
        var off: usize = 0;
        for (0..c.chunks) |ci| {
            const chunk_key = try formatChunkKey(&chunk_key_buf, self.key_namespace, ns, c.n, c.hash, ci);
            const chunk_dl = @min(overall_dl, crt.monotonicMs() + chunkDeadlineMs(BLOB_DEADLINE_MS, self.chunk_bytes));
            try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "GET", chunk_key }), chunk_dl);
            const part = (try conn.readBulkAlloc(allocator, self.chunk_bytes, chunk_dl)) orelse {
                allocator.free(out);
                self.releaseStaged(c.total_bytes);
                return null;
            };
            defer allocator.free(part);
            if ((ci + 1 < c.chunks and part.len != self.chunk_bytes) or off + part.len > out.len) {
                allocator.free(out);
                self.releaseStaged(c.total_bytes);
                return null;
            }
            @memcpy(out[off .. off + part.len], part);
            off += part.len;
        }
        if (off != out.len) {
            allocator.free(out);
            self.releaseStaged(c.total_bytes);
            return null;
        }
        return out;
    }

    fn fetchFromConn(
        self: *ValkeyTier,
        conn: *RespConn,
        allocator: std.mem.Allocator,
        ns: Namespace,
        anchor: u64,
        prompt_ids: []const u32,
        local_best: usize,
    ) !?FetchedSnapshot {
        var key_buf: [256]u8 = undefined;
        var cmd_buf: [512]u8 = undefined;
        const overall_dl = crt.monotonicMs() + FETCH_TOTAL_DEADLINE_MS;
        const meta_dl = @min(overall_dl, crt.monotonicMs() + META_DEADLINE_MS);
        const idx_key = try formatIndexKey(&key_buf, self.key_namespace, ns, anchor);
        try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "HGETALL", idx_key }), meta_dl);
        const pairs = try conn.readBulkArrayAllocMode(allocator, MAX_HKEYS_ITEMS * 2, MAX_HKEYS_BYTES * 2, meta_dl, true);
        defer {
            for (pairs) |p| allocator.free(p);
            allocator.free(pairs);
        }
        if (pairs.len < 2) return null;

        const candidates = try rankIndexPairsFor(allocator, pairs, prompt_ids.len, local_best, self.chunk_bytes);
        defer allocator.free(candidates);
        for (candidates) |c| {
            if (crt.monotonicMs() >= overall_dl) return error.TimedOut;
            if (self.isSkipped(ns, c.n, c.hash)) continue;
            if (prefixHash(prompt_ids[0..c.n]) != c.hash) continue;
            if (c.chunks == 1) {
                if (!self.reserveStaged(self.chunk_bytes)) return null;
                const blob_dl = @min(overall_dl, crt.monotonicMs() + chunkDeadlineMs(BLOB_DEADLINE_MS, self.chunk_bytes));
                var blob_key_buf: [256]u8 = undefined;
                const blob_key = formatBlobKey(&blob_key_buf, self.key_namespace, ns, c.n, c.hash) catch {
                    self.releaseStaged(self.chunk_bytes);
                    continue;
                };
                conn.writeAll(writeRespCommand(&cmd_buf, &.{ "GET", blob_key }) catch {
                    self.releaseStaged(self.chunk_bytes);
                    continue;
                }, blob_dl) catch |err| {
                    self.releaseStaged(self.chunk_bytes);
                    return err;
                };
                const maybe_blob = conn.readBulkAlloc(allocator, self.chunk_bytes, blob_dl) catch |err| {
                    self.releaseStaged(self.chunk_bytes);
                    return err;
                };
                if (maybe_blob) |blob| {
                    // Trim reservation from chunk_bytes down to actual payload size.
                    if (self.chunk_bytes > blob.len) self.releaseStaged(self.chunk_bytes - blob.len);
                    self.refreshTtlBestEffort(conn, idx_key, ns, c);
                    return .{ .n = c.n, .hash = c.hash, .bytes = blob };
                }
                self.releaseStaged(self.chunk_bytes);
            } else if (try self.fetchChunked(conn, allocator, ns, c, overall_dl)) |blob| {
                self.refreshTtlBestEffort(conn, idx_key, ns, c);
                return .{ .n = c.n, .hash = c.hash, .bytes = blob };
            }
            var field_buf: [64]u8 = undefined;
            const field = formatIndexField(&field_buf, c.n, c.hash) catch continue;
            const hdel_cmd = writeRespCommand(&cmd_buf, &.{ "HDEL", idx_key, field }) catch continue;
            const hdel_dl = @min(overall_dl, crt.monotonicMs() + META_DEADLINE_MS);
            conn.writeAll(hdel_cmd, hdel_dl) catch return null;
            _ = conn.readInteger(hdel_dl) catch return null;
            if (c.chunks > 1) self.unlinkKeysBestEffort(conn, ns, c.n, c.hash, c.chunks);
        }
        return null;
    }

    pub fn fetchBestSnapshot(
        self: *ValkeyTier,
        allocator: std.mem.Allocator,
        ns: Namespace,
        anchor: u64,
        prompt_ids: []const u32,
        local_best: usize,
    ) !?FetchedSnapshot {
        if (self.inCooldown()) return error.InCooldown;
        var conn = dialEndpoint(self.endpoint, self.env_password, crt.monotonicMs() + META_DEADLINE_MS) catch |err| {
            return self.failFetch(err);
        };
        defer conn.close();
        return self.fetchFromConn(&conn, allocator, ns, anchor, prompt_ids, local_best) catch |err| {
            if (err == error.RespTooLarge) {
                log.warn("[valkey-cache] skipping oversized index hash for anchor={x:0>16}\n", .{anchor});
                return null;
            }
            return self.failFetch(err);
        };
    }

    fn failFetch(self: *ValkeyTier, err: anyerror) anyerror {
        self.tripCooldown(@errorName(err));
        return err;
    }

    pub fn stageBeforeQueue(self: *ValkeyTier, sch: *Scheduler, slot: *const Slot) void {
        if (sch.inference_thread == null or
            sch.shutdown.load(.acquire) or
            !slotBasicEligible(slot) or
            slot.full_prompt.len < MIN_REMOTE_TOKENS)
        {
            return;
        }
        const ns = slotNamespace(sch, slot) orelse return;
        const local_best = publishedLocalBest(sch, slot);
        if (slot.full_prompt.len -| local_best < MIN_REMOTE_TOKENS) return;

        const t0 = crt.monotonicMs();
        const anchor = anchorHash(slot.full_prompt);
        const hit = (self.fetchBestSnapshot(sch.allocator, ns, anchor, slot.full_prompt, local_best) catch return) orelse {
            if (self.metrics) |m| m.valkey_cache_misses_total.inc();
            return;
        };
        defer {
            self.releaseStaged(hit.bytes.len);
            sch.allocator.free(hit.bytes);
        }
        if (sch.shutdown.load(.acquire)) return;

        var req: requests.CacheImportRequest = .{
            .model = slot.model,
            .body = hit.bytes,
            .allocator = sch.allocator,
        };
        peer_transfer.importCache(sch, &req) catch |err| {
            if (self.metrics) |m| m.valkey_cache_errors_total.inc();
            log.warn("[valkey-cache] import n={d} failed: {s}\n", .{ hit.n, @errorName(err) });
            return;
        };
        switch (req.outcome) {
            .ok => |stats| {
                if (stats.n >= MIN_REMOTE_TOKENS and stats.n <= slot.full_prompt.len) {
                    self.markExported(ns, stats.n, prefixHash(slot.full_prompt[0..stats.n]));
                }
                if (self.metrics) |m| {
                    m.valkey_cache_hits_total.inc();
                    m.valkey_cache_tokens_restored_total.add(stats.n);
                    m.valkey_cache_bytes_restored_total.add(stats.bytes);
                }
                log.info(
                    "[valkey-cache] restored n={d} bytes={d} ({d} ms)\n",
                    .{ stats.n, stats.bytes, @max(crt.monotonicMs() - t0, 0) },
                );
            },
            .refused => |reason| {
                if (reason == .stale) {
                    self.markExported(ns, hit.n, hit.hash);
                } else {
                    self.markSkipped(ns, hit.n, hit.hash);
                }
            },
        }
    }

    pub fn onSlotCommitted(self: *ValkeyTier, sch: *Scheduler, slot: *const Slot, committed_ids: []const u32) void {
        if (!slotBasicEligible(slot)) return;
        const ns = slotNamespace(sch, slot) orelse return;
        if (committed_ids.len <= slot.full_prompt.len) {
            self.exportSlice(sch, slot, ns, committed_ids);
        } else {
            self.exportSlice(sch, slot, ns, slot.full_prompt);
            if (committed_ids.len - slot.full_prompt.len >= minExportDelta(slot.full_prompt.len)) {
                self.exportSlice(sch, slot, ns, committed_ids);
            }
        }
    }

    fn exportSlice(self: *ValkeyTier, sch: *Scheduler, slot: *const Slot, ns: Namespace, ids: []const u32) void {
        if (ids.len < MIN_REMOTE_TOKENS or self.inCooldown() or self.coveredByExported(ns, ids)) return;
        const cfg = slot.model.config orelse return;
        const room = blk: {
            self.queue_mu.lockUncancelable(self.io);
            defer self.queue_mu.unlock(self.io);
            if (self.stop or self.queue.items.len >= MAX_QUEUED_JOBS) break :blk @as(usize, 0);
            break :blk MAX_QUEUED_BYTES -| self.queued_bytes;
        };
        const headroom = prefill_chunk.prefillHeadroomNow(cfg, budget.stagedHostBytes(sch));
        const max_bytes: usize = @intCast(@min(@as(u64, room), headroom));
        if (max_bytes < MIN_EXPORT_HEADROOM_BYTES) return;

        const outcome = peer_transfer.exportWireModule(
            sch.allocator,
            sch.io,
            sch,
            slot.model,
            ids,
            slot.has_tools,
            slot.cache.config,
            slot.cache_variant,
            slot.cache_key,
            max_bytes,
        ) catch return;
        if (outcome != .ok) return;
        const exp = outcome.ok;
        if (exp.n < MIN_REMOTE_TOKENS or exp.n > ids.len or self.coveredByExported(ns, ids[0..exp.n])) {
            sch.allocator.free(exp.bytes);
            return;
        }
        self.enqueue(.{
            .ns = ns,
            .anchor = anchorHash(ids[0..exp.n]),
            .n = exp.n,
            .hash = prefixHash(ids[0..exp.n]),
            .bytes = exp.bytes,
        });
    }

    fn enqueue(self: *ValkeyTier, job: ExportJob) void {
        self.queue_mu.lockUncancelable(self.io);
        const ok = !self.stop and
            self.queue.items.len < MAX_QUEUED_JOBS and
            job.bytes.len <= MAX_QUEUED_BYTES -| self.queued_bytes and
            self.reserveStaged(job.bytes.len) and
            (self.queue.append(self.allocator, job) catch null) != null;
        if (ok) {
            self.queued_bytes += job.bytes.len;
            self.queue_cond.signal(self.io);
        }
        self.queue_mu.unlock(self.io);
        if (!ok) self.allocator.free(job.bytes);
    }

    fn writerMain(self: *ValkeyTier) void {
        var conn: RespConn = .{};
        defer conn.close();
        while (true) {
            self.queue_mu.lockUncancelable(self.io);
            while (!self.stop and self.queue.items.len == 0) {
                self.queue_cond.waitUncancelable(self.io, &self.queue_mu);
            }
            if (self.stop) {
                self.in_flight = null;
                self.queue_mu.unlock(self.io);
                return;
            }
            const job = self.queue.orderedRemove(0);
            self.queued_bytes -= job.bytes.len;
            self.in_flight = .{ .ns = job.ns, .n = job.n, .hash = job.hash };
            self.queue_mu.unlock(self.io);

            const was_open = conn.isOpen();
            if (self.storeJob(&conn, job)) |_| {
                self.markExported(job.ns, job.n, job.hash);
            } else |first_err| {
                const retryable = was_open and first_err != error.InCooldown and first_err != error.RespServerError;
                if (first_err != error.RespServerError) conn.close();
                if (retryable) {
                    if (self.storeJob(&conn, job)) |_| {
                        self.markExported(job.ns, job.n, job.hash);
                    } else |retry_err| {
                        if (retry_err != error.RespServerError) conn.close();
                        if (retry_err != error.InCooldown) self.tripCooldown(@errorName(retry_err));
                    }
                } else if (first_err != error.InCooldown) {
                    self.tripCooldown(@errorName(first_err));
                }
            }
            self.queue_mu.lockUncancelable(self.io);
            self.in_flight = null;
            self.queue_mu.unlock(self.io);
            self.releaseStaged(job.bytes.len);
            self.allocator.free(job.bytes);
        }
    }

    fn writeSetKey(self: *ValkeyTier, conn: *RespConn, key: []const u8, payload: []const u8) !void {
        var cmd_buf: [640]u8 = undefined;
        var ttl_buf: [16]u8 = undefined;
        const deadline = crt.monotonicMs() + chunkDeadlineMs(STORE_DEADLINE_MS, payload.len);
        const argc: usize = if (self.endpoint.ttl_secs > 0) 5 else 3;
        const set_hdr = try std.fmt.bufPrint(
            &cmd_buf,
            "*{d}\r\n$3\r\nSET\r\n${d}\r\n{s}\r\n${d}\r\n",
            .{ argc, key.len, key, payload.len },
        );
        try conn.writeAll(set_hdr, deadline);
        try conn.writeAll(payload, deadline);
        if (self.endpoint.ttl_secs > 0) {
            const ttl_str = try std.fmt.bufPrint(&ttl_buf, "{d}", .{self.endpoint.ttl_secs});
            const ex_tail = try std.fmt.bufPrint(&cmd_buf, "\r\n$2\r\nEX\r\n${d}\r\n{s}\r\n", .{ ttl_str.len, ttl_str });
            try conn.writeAll(ex_tail, deadline);
        } else {
            try conn.writeAll("\r\n", deadline);
        }
        try conn.expectSimpleOk(deadline);
    }

    fn storeJob(self: *ValkeyTier, conn: *RespConn, job: ExportJob) !void {
        if (self.inCooldown()) return error.InCooldown;
        const t0 = crt.monotonicMs();
        if (!conn.isOpen()) {
            conn.* = try dialEndpoint(self.endpoint, self.env_password, t0 + META_DEADLINE_MS);
        }

        var idx_buf: [256]u8 = undefined;
        var field_buf: [64]u8 = undefined;
        var val_buf: [64]u8 = undefined;
        var blob_buf: [280]u8 = undefined;
        var cmd_buf: [640]u8 = undefined;
        var ttl_buf: [16]u8 = undefined;

        var written_chunks: usize = 0;
        errdefer if (written_chunks > 0) self.unlinkKeysBestEffort(conn, job.ns, job.n, job.hash, written_chunks);

        const idx_key = try formatIndexKey(&idx_buf, self.key_namespace, job.ns, job.anchor);
        const field = try formatIndexField(&field_buf, job.n, job.hash);
        const idx_val: []const u8 = if (job.bytes.len <= self.chunk_bytes) blk: {
            const blob_key = try formatBlobKey(&blob_buf, self.key_namespace, job.ns, job.n, job.hash);
            try self.writeSetKey(conn, blob_key, job.bytes);
            written_chunks = 1;
            break :blk "1";
        } else blk: {
            const n_chunks = (job.bytes.len + self.chunk_bytes - 1) / self.chunk_bytes;
            if (n_chunks > MAX_CHUNKS) return error.RespTooLarge;
            for (0..n_chunks) |ci| {
                const start = ci * self.chunk_bytes;
                const end = @min(start + self.chunk_bytes, job.bytes.len);
                const chunk_key = try formatChunkKey(&blob_buf, self.key_namespace, job.ns, job.n, job.hash, ci);
                try self.writeSetKey(conn, chunk_key, job.bytes[start..end]);
                written_chunks = ci + 1;
            }
            break :blk try std.fmt.bufPrint(&val_buf, "{d}:{d}", .{ n_chunks, job.bytes.len });
        };

        const meta_dl = crt.monotonicMs() + META_DEADLINE_MS;
        try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "HSET", idx_key, field, idx_val }), meta_dl);
        _ = try conn.readInteger(meta_dl);
        if (self.endpoint.ttl_secs > 0) {
            const ttl_str = try std.fmt.bufPrint(&ttl_buf, "{d}", .{self.endpoint.ttl_secs});
            try conn.writeAll(try writeRespCommand(&cmd_buf, &.{ "EXPIRE", idx_key, ttl_str }), meta_dl);
            _ = try conn.readInteger(meta_dl);
        }
        written_chunks = 0;
        if (self.metrics) |m| {
            m.valkey_cache_stores_total.inc();
            m.valkey_cache_bytes_stored_total.add(job.bytes.len);
        }
        log.info("[valkey-cache] stored n={d} bytes={d} ({d} ms)\n", .{ job.n, job.bytes.len, @max(crt.monotonicMs() - t0, 0) });
    }
};

test "valkey_tier: namespace, digest matching, pack_identity, candidate ranking, RESP2 round-trip and drip deadline" {
    const ns = Namespace.compute(1, 2, 3, 0, true, kv_quant.KVQuantConfig.dense);
    try std.testing.expect(!std.meta.eql(ns, Namespace.compute(1, 99, 3, 0, true, kv_quant.KVQuantConfig.dense)));
    try std.testing.expect(!std.meta.eql(ns, Namespace.compute(1, 2, 3, 0, false, kv_quant.KVQuantConfig.dense)));

    var idx_buf: [256]u8 = undefined;
    const idx_key = try formatIndexKey(&idx_buf, "studio:prod", ns, 0x1234);
    try std.testing.expect(std.mem.startsWith(u8, idx_key, "studio:prod:kv:v1:idx:"));

    var f_a: [64]u8 = undefined;
    var f_b: [64]u8 = undefined;
    var f_c: [64]u8 = undefined;
    const ranked = try rankIndexPairs(
        std.testing.allocator,
        &.{
            try formatIndexField(&f_a, 512, 0xaa),
            "1",
            "bad",
            "1",
            "128:0000000000000001",
            "1",
            try formatIndexField(&f_b, 4096, 0xbb),
            "3:768",
            try formatIndexField(&f_c, 8192, 0xcc),
            "1",
        },
        6000,
        300,
    );
    defer std.testing.allocator.free(ranked);
    try std.testing.expectEqual(@as(usize, 2), ranked.len);
    try std.testing.expectEqual(@as(usize, 4096), ranked[0].n);
    try std.testing.expectEqual(@as(usize, 3), ranked[0].chunks);
    try std.testing.expectEqual(@as(usize, 768), ranked[0].total_bytes);
    try std.testing.expectEqual(@as(usize, 512), ranked[1].n);
    try std.testing.expectEqual(@as(usize, 1), ranked[1].chunks);
    try std.testing.expectEqual(@as(usize, 256), minExportDelta(4096));
    try std.testing.expectEqual(@as(usize, 31250), minExportDelta(1_000_000));

    var ids: [512]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(i + 1);
    const digests = [_]HotCacheDigest{
        .{
            .fingerprint = 1,
            .len = 384,
            .kv_bytes = 1024,
            .restorable_len = 384,
            .prefix_hash = prefixHash(ids[0..384]),
            .variant = 0,
            .has_tools = false,
            .quant = kv_quant.KVQuantConfig.dense,
        },
    };
    try std.testing.expectEqual(@as(usize, 384), localBestFromDigests(&digests, &ids, 0, false, kv_quant.KVQuantConfig.dense));
    try std.testing.expectEqual(@as(usize, 0), localBestFromDigests(&digests, &ids, 0, true, kv_quant.KVQuantConfig.dense));
    try std.testing.expectEqual(@as(usize, 0), localBestFromDigests(&digests, ids[0..300], 0, false, kv_quant.KVQuantConfig.dense));

    var tmp_a = std.testing.tmpDir(.{});
    defer tmp_a.cleanup();
    var tmp_b = std.testing.tmpDir(.{});
    defer tmp_b.cleanup();
    const io = std.testing.io;
    try tmp_a.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3\"}" });
    try tmp_b.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3\"}" });
    try tmp_a.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789abcdef_weight_A_payload" });
    try tmp_b.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789abcdef_weight_B_payload" });

    var pa: [std.fs.max_path_bytes]u8 = undefined;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    var ja: ?*pack_identity.Job = null;
    var jb: ?*pack_identity.Job = null;
    defer pack_identity.drop(&ja);
    defer pack_identity.drop(&jb);
    try pack_identity.start(io, std.testing.allocator, &ja, pa[0..try tmp_a.dir.realPathFile(io, ".", &pa)]);
    try pack_identity.start(io, std.testing.allocator, &jb, pb[0..try tmp_b.dir.realPathFile(io, ".", &pb)]);
    try std.testing.expect((try pack_identity.waitReady(io, ja)) != (try pack_identity.waitReady(io, jb)));

    if (comptime is_windows) return;
    var fds: [2]c_int = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds));
    try setNonblock(fds[0]);
    try setNonblock(fds[1]);
    var client: RespConn = .{ .fd = fds[0] };
    defer client.close();
    var server: RespConn = .{ .fd = fds[1] };
    defer server.close();

    const dl = crt.monotonicMs() + 2_000;
    try server.writeAll("-NOAUTH\r\n$1048576\r\n", dl);
    try std.testing.expectError(error.RespServerError, client.expectSimpleOk(dl));
    try std.testing.expectError(error.RespTooLarge, client.readBulkAlloc(std.testing.allocator, 1024, dl));

    // Reject oversized total_bytes, signed/separator ints, and malformed HGETALL frames.
    try std.testing.expect(parseIndexValueFor("2:4294967296", CHUNK_BYTES) == null);
    try std.testing.expect(parseIndexValueFor("2:1_000", CHUNK_BYTES) == null);
    try std.testing.expect(parseIndexField("+512:0000000000000001") == null);
    {
        const bad_frames = [_][]const u8{
            "*1\r\n",
            "*2\r\n$1\r\na\r\n$-1\r\n",
            "*-2\r\n",
        };
        for (bad_frames) |frame| {
            var bfds: [2]c_int = undefined;
            try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &bfds));
            try setNonblock(bfds[0]);
            try setNonblock(bfds[1]);
            var bc: RespConn = .{ .fd = bfds[0] };
            defer bc.close();
            var bs: RespConn = .{ .fd = bfds[1] };
            defer bs.close();
            try bs.writeAll(frame, dl);
            try std.testing.expectError(error.BadRespFrame, bc.readBulkArrayAllocMode(std.testing.allocator, 8, 1024, dl, true));
        }
        try server.writeAll("$-2\r\n", dl);
        try std.testing.expectError(error.BadRespFrame, client.readBulkAlloc(std.testing.allocator, 1024, dl));
    }

    var tier: ValkeyTier = .{
        .allocator = std.testing.allocator,
        .io = io,
        .key_namespace = "team-alpha",
        .endpoint = .{ .host = "127.0.0.1", .ttl_secs = 120 },
    };
    // Verify in_flight suppresses near-duplicate (+485 tok) exports before store completes.
    tier.in_flight = .{ .ns = ns, .n = 400, .hash = prefixHash(ids[0..400]) };
    try std.testing.expect(tier.coveredByExported(ns, ids[0..512]));
    tier.in_flight = null;
    try std.testing.expect(!tier.coveredByExported(ns, ids[0..512]));

    try server.writeAll("+OK\r\n:1\r\n:1\r\n", dl);
    try tier.storeJob(&client, .{
        .ns = ns,
        .anchor = anchorHash(&ids),
        .n = ids.len,
        .hash = prefixHash(&ids),
        .bytes = @constCast("MSVPFC-wire"),
    });
    for (0..3) |_| {
        const cmd = try server.readBulkArrayAlloc(std.testing.allocator, 8, 4096, dl);
        for (cmd) |a| std.testing.allocator.free(a);
        std.testing.allocator.free(cmd);
    }

    var fbuf: [64]u8 = undefined;
    var rbuf: [512]u8 = undefined;
    const fld = try formatIndexField(&fbuf, ids.len, prefixHash(&ids));
    try server.writeAll(
        try std.fmt.bufPrint(&rbuf, "*2\r\n${d}\r\n{s}\r\n$1\r\n1\r\n$11\r\nMSVPFC-wire\r\n:1\r\n:1\r\n", .{ fld.len, fld }),
        dl,
    );
    {
        const hit = (try tier.fetchFromConn(&client, std.testing.allocator, ns, anchorHash(&ids), &ids, 0)).?;
        defer {
            tier.releaseStaged(hit.bytes.len);
            std.testing.allocator.free(hit.bytes);
        }
        try std.testing.expectEqualStrings("MSVPFC-wire", hit.bytes);
    }
    try std.testing.expectEqual(@as(u64, 0), tier.stagedBytes());
    // HGETALL, GET, EXPIRE idx, EXPIRE blob
    for (0..4) |_| {
        const cmd = try server.readBulkArrayAlloc(std.testing.allocator, 8, 4096, dl);
        for (cmd) |a| std.testing.allocator.free(a);
        std.testing.allocator.free(cmd);
    }

    try server.writeAll(
        try std.fmt.bufPrint(&rbuf, "*2\r\n${d}\r\n{s}\r\n$1\r\n1\r\n$-1\r\n:1\r\n", .{ fld.len, fld }),
        dl,
    );
    try std.testing.expect((try tier.fetchFromConn(&client, std.testing.allocator, ns, anchorHash(&ids), &ids, 0)) == null);
    for (0..3) |_| {
        const cmd = try server.readBulkArrayAlloc(std.testing.allocator, 8, 4096, dl);
        for (cmd) |a| std.testing.allocator.free(a);
        std.testing.allocator.free(cmd);
    }

    // Multi-chunk store + restore (with TTL refresh) + missing middle chunk cleanup (HDEL + UNLINK x3).
    tier.chunk_bytes = 4;
    try server.writeAll("+OK\r\n+OK\r\n+OK\r\n:1\r\n:1\r\n", dl);
    try tier.storeJob(&client, .{
        .ns = ns,
        .anchor = anchorHash(&ids),
        .n = ids.len,
        .hash = prefixHash(&ids),
        .bytes = @constCast("MSVPFC-wire"),
    });
    for (0..5) |_| {
        const cmd = try server.readBulkArrayAlloc(std.testing.allocator, 8, 4096, dl);
        for (cmd) |a| std.testing.allocator.free(a);
        std.testing.allocator.free(cmd);
    }
    try server.writeAll(
        try std.fmt.bufPrint(
            &rbuf,
            "*2\r\n${d}\r\n{s}\r\n$4\r\n3:11\r\n$4\r\nMSVP\r\n$4\r\nFC-w\r\n$3\r\nire\r\n:1\r\n:1\r\n:1\r\n:1\r\n",
            .{ fld.len, fld },
        ),
        dl,
    );
    {
        const chunked_hit = (try tier.fetchFromConn(&client, std.testing.allocator, ns, anchorHash(&ids), &ids, 0)).?;
        defer {
            tier.releaseStaged(chunked_hit.bytes.len);
            std.testing.allocator.free(chunked_hit.bytes);
        }
        try std.testing.expectEqualStrings("MSVPFC-wire", chunked_hit.bytes);
    }
    try std.testing.expectEqual(@as(u64, 0), tier.stagedBytes());
    // HGETALL, 3x GET, EXPIRE idx, 3x EXPIRE chunk
    for (0..8) |_| {
        const cmd = try server.readBulkArrayAlloc(std.testing.allocator, 8, 4096, dl);
        for (cmd) |a| std.testing.allocator.free(a);
        std.testing.allocator.free(cmd);
    }
    try server.writeAll(
        try std.fmt.bufPrint(
            &rbuf,
            "*2\r\n${d}\r\n{s}\r\n$4\r\n3:11\r\n$4\r\nMSVP\r\n$-1\r\n:1\r\n:1\r\n:1\r\n:1\r\n",
            .{ fld.len, fld },
        ),
        dl,
    );
    try std.testing.expect((try tier.fetchFromConn(&client, std.testing.allocator, ns, anchorHash(&ids), &ids, 0)) == null);
    try std.testing.expectEqual(@as(u64, 0), tier.stagedBytes());

    var fds2: [2]c_int = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds2));
    try setNonblock(fds2[0]);
    var drip_client: RespConn = .{ .fd = fds2[0] };
    defer drip_client.close();
    const dt = try std.Thread.spawn(.{}, struct {
        fn run(fd: c_int) void {
            defer _ = std.c.close(fd);
            _ = std.c.send(fd, "$64\r\n", 5, 0);
            for (0..20) |_| {
                var ts = std.c.timespec{ .sec = 0, .nsec = 20 * 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
                const send_flags: u32 = if (comptime is_linux) std.posix.MSG.NOSIGNAL else 0;
                if (std.c.send(fd, "x", 1, send_flags) <= 0) break;
            }
        }
    }.run, .{fds2[1]});
    defer dt.join();
    const t0 = crt.monotonicMs();
    try std.testing.expectError(error.TimedOut, drip_client.readBulkAlloc(std.testing.allocator, 1024, t0 + 110));
    try std.testing.expect(crt.monotonicMs() - t0 < 400);
}
