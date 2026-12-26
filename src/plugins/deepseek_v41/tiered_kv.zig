//! Zero-SSD Limen-TieredKV for DeepSeek-V4.1:
//! 1. Bit-exact lossless FP4 (`e2m1` + `e4m3`/`ue8m0`) snapshot packing for `comp` (`[N, 512]` bf16 <-> `[N, 72]` u32)
//!    and `idx_k` (`[N, 128]` bf16 <-> `[N, 17]` u32), shrinking Valkey and TB5 RDMA snapshot transfers by 3.60x.
//! 2. Deterministic `Lower-O(1)` `[Anchor 256 | Surprise 1,792 | Rolling Tail 2,048]` compaction on lower encoder
//!    KV-source owners (`li < ced_split`), keeping upper decoder KV sources (`L20`) un-evicted for full-horizon recall.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const cache_codec = @import("cache_codec.zig");
const dsv41 = @import("deepseek_v41.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = dsv41.Scope;

pub const CAP: usize = cache_codec.lower_o1_cap;
pub const ANCHOR: usize = 256;
pub const SURPRISE: usize = 1792;
pub const RECENT: usize = 2048;
pub const STEP: usize = cache_codec.lower_o1_step;
pub const COMP_PACKED_WIDTH: usize = cache_codec.comp_packed_width;
pub const IDX_PACKED_WIDTH: usize = cache_codec.idx_packed_width;

comptime {
    std.debug.assert(ANCHOR + SURPRISE + RECENT == CAP);
}

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/tiered_kv_fp4.metal");

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Closed-form row count retained on a `Lower-O(1)` source after `raw_used` pooled groups have completed.
pub fn expectedUsed(raw_used: usize, active: bool) usize {
    if (!active or raw_used <= CAP) return raw_used;
    return raw_used - ((raw_used - CAP) / STEP) * STEP;
}

pub const Kernels = struct {
    pack_comp: mlx.mlx_fast_metal_kernel,
    unpack_comp: mlx.mlx_fast_metal_kernel,
    pack_idx: mlx.mlx_fast_metal_kernel,
    unpack_idx: mlx.mlx_fast_metal_kernel,
    score: mlx.mlx_fast_metal_kernel,

    pub fn init() !Kernels {
        const pc = try dsv41.buildKernel("dsv41_pack_comp_fp4", &.{"x"}, &.{"out"}, SOURCE, "#define TIERED_OP 0\n");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(pc);
        const uc = try dsv41.buildKernel("dsv41_unpack_comp_fp4", &.{"x"}, &.{"out"}, SOURCE, "#define TIERED_OP 1\n");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(uc);
        const pi = try dsv41.buildKernel("dsv41_pack_idx_fp4", &.{"x"}, &.{"out"}, SOURCE, "#define TIERED_OP 2\n");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(pi);
        const ui = try dsv41.buildKernel("dsv41_unpack_idx_fp4", &.{"x"}, &.{"out"}, SOURCE, "#define TIERED_OP 3\n");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(ui);
        const sc = try dsv41.buildKernel("dsv41_tiered_kv_score", &.{ "idx_k", "comp", "meta" }, &.{"out"}, SOURCE, "#define TIERED_OP 4\n");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(sc);
        return .{ .pack_comp = pc, .unpack_comp = uc, .pack_idx = pi, .unpack_idx = ui, .score = sc };
    }

    pub fn deinit(self: *const Kernels) void {
        _ = mlx.mlx_fast_metal_kernel_free(self.pack_comp);
        _ = mlx.mlx_fast_metal_kernel_free(self.unpack_comp);
        _ = mlx.mlx_fast_metal_kernel_free(self.pack_idx);
        _ = mlx.mlx_fast_metal_kernel_free(self.unpack_idx);
        _ = mlx.mlx_fast_metal_kernel_free(self.score);
    }
};

fn apply1(kern: mlx.mlx_fast_metal_kernel, x: A, out_shape: [2]c_int, out_dt: mlx.mlx_dtype, grid: [3]c_int, tg: [3]c_int, s: S) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 2, out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg[0], tg[1], tg[2]));
    const iv = mlx.mlx_vector_array_new_value(x);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Packs `comp` `[rows, 512]` `.bfloat16` -> `[rows, 72]` `.uint32` (caller frees returned array).
pub fn packComp(k: *const Kernels, x: A, s: S) !A {
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] != 512 or mlx.mlx_array_dtype(x) != .bfloat16) return error.Dsv41CacheShape;
    return apply1(k.pack_comp, x, .{ sh[0], ci(COMP_PACKED_WIDTH) }, .uint32, .{ 256, sh[0], 1 }, .{ 32, 1, 1 }, s);
}

/// Unpacks `comp` `[rows, 72]` `.uint32` -> `[rows, 512]` `.bfloat16` (caller frees returned array).
pub fn unpackComp(k: *const Kernels, x: A, s: S) !A {
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] != ci(COMP_PACKED_WIDTH) or mlx.mlx_array_dtype(x) != .uint32) return error.Dsv41CacheShape;
    return apply1(k.unpack_comp, x, .{ sh[0], 512 }, .bfloat16, .{ 512, sh[0], 1 }, .{ 256, 1, 1 }, s);
}

/// Packs `idx_k` `[rows, 128]` `.bfloat16` -> `[rows, 17]` `.uint32` (caller frees returned array).
pub fn packIdx(k: *const Kernels, x: A, s: S) !A {
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] != 128 or mlx.mlx_array_dtype(x) != .bfloat16) return error.Dsv41CacheShape;
    return apply1(k.pack_idx, x, .{ sh[0], ci(IDX_PACKED_WIDTH) }, .uint32, .{ 32, sh[0], 1 }, .{ 32, 1, 1 }, s);
}

/// Unpacks `idx_k` `[rows, 17]` `.uint32` -> `[rows, 128]` `.bfloat16` (caller frees returned array).
pub fn unpackIdx(k: *const Kernels, x: A, s: S) !A {
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] != ci(IDX_PACKED_WIDTH) or mlx.mlx_array_dtype(x) != .uint32) return error.Dsv41CacheShape;
    return apply1(k.unpack_idx, x, .{ sh[0], 128 }, .bfloat16, .{ 128, sh[0], 1 }, .{ 128, 1, 1 }, s);
}

/// Whether layer `li` is an encoder KV+index owner subject to `Lower-O(1)` compaction.
pub fn isLowerSource(m: *const dsv41.Dsv41Model, li: usize) bool {
    const split = m.ced_split orelse return false;
    return m.tiered_kv and li < split and m.isKvSource(li) and m.isOwner(li);
}

fn scoreMiddle(sc: *Scope, k: *const Kernels, idx_buf: A, comp_buf: A, anchor: usize, mid_len: usize) !A {
    const meta = try sc.ints(&.{ @intCast(anchor), @intCast(mid_len) }, &.{2});
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, ci(mid_len) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(mid_len), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    const ins = [_]A{ idx_buf, comp_buf, meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k.score, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

fn replaceCompacted(sc: *Scope, rows: *dsv41.Rows, keep_idx: A, target: usize, new_cap: usize) !void {
    const gathered = try sc.take(rows.buf, keep_idx, 0);
    const pad = try sc.zeros(&.{ ci(new_cap - target), ci(rows.width) }, rows.dtype);
    const next_buf = try sc.concat(&.{ gathered, pad }, 0);
    const held = sc.out(next_buf);
    if (rows.buf.ctx != null) _ = mlx.mlx_array_free(rows.buf);
    rows.evicted += rows.used - target;
    rows.used = target;
    rows.cap = new_cap;
    rows.buf = held;
}

/// Compacts `comp` and `idx_k` in lockstep down to `target` (`>= CAP`) rows on the GPU using `m.topk_kernel`.
pub fn compactPair(sc: *Scope, m: *const dsv41.Dsv41Model, k: *const Kernels, comp: *dsv41.Rows, idx_k: *dsv41.Rows, target: usize) !void {
    if (comp.used <= target) return;
    std.debug.assert(comp.used == idx_k.used and target >= CAP);
    const used = comp.used;
    const tail_keep = target - ANCHOR - SURPRISE;
    const mid_len = used - ANCHOR - tail_keep;
    const scores = try scoreMiddle(sc, k, idx_k.buf, comp.buf, ANCHOR, mid_len);
    const top_rel = try sc.reshape(try dsv41.topkRows(sc, m, scores, SURPRISE), &.{ci(SURPRISE)});
    const mid_idx = try sc.add(top_rel, try sc.i(ci(ANCHOR)));
    const head_idx = try sc.astype(try sc.arange(0, ANCHOR), .int32);
    const tail_idx = try sc.astype(try sc.arange(used - tail_keep, used), .int32);
    const keep_idx = try sc.concat(&.{ head_idx, mid_idx, tail_idx }, 0);
    const min_cap = try cache_codec.rowCapacity(target, target + 1);
    const new_cap = @max(CAP + STEP + 64, min_cap);
    try replaceCompacted(sc, comp, keep_idx, target, new_cap);
    try replaceCompacted(sc, idx_k, keep_idx, target, new_cap);
}

/// Compacts any lower encoder KV-source owner on `st` whose `used` passed `expectedUsed(st.n / ratio, true)`.
pub fn compactState(sc: *Scope, m: *const dsv41.Dsv41Model, st: *dsv41.State) !void {
    if (!m.tiered_kv) return;
    const k = &(m.tiered_kernels orelse return);
    const split = m.ced_split orelse return;
    for (0..@min(split, st.layers.len)) |li| {
        if (!isLowerSource(m, li)) continue;
        const ls = &st.layers[li];
        const comp = &(ls.comp orelse continue);
        const idx_k = &(ls.idx_k orelse continue);
        const r = m.ratio(li);
        if (r == 0) continue;
        const target = expectedUsed(st.n / r, true);
        if (comp.used > target) try compactPair(sc, m, k, comp, idx_k, target);
    }
}

// ── tests ──

const testing = std.testing;

test "dsv41 tiered_kv: expectedUsed stays in [4096, 4607] past CAP with monotonic STEP evictions" {
    for ([_]usize{ 0, 1, 255, 4095, 4096 }) |r| {
        try testing.expectEqual(r, expectedUsed(r, true));
        try testing.expectEqual(r, expectedUsed(r, false));
    }
    var prev_evicted: usize = 0;
    for (4096..25000) |r| {
        const u = expectedUsed(r, true);
        try testing.expect(u >= CAP and u < CAP + STEP);
        const ev = r - u;
        try testing.expectEqual(@as(usize, 0), ev % STEP);
        try testing.expect(ev >= prev_evicted);
        prev_evicted = ev;
    }
    try testing.expectEqual(@as(usize, 4384), expectedUsed(500_000, true));
}

test "dsv41 tiered_kv: FP4 pack and unpack round-trip QK=3 comp and QK=2 idx_k with zero bit diffs" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const s = mlx.gpuStream();
    var sc = Scope.init(gpa, s);
    defer sc.deinit();

    const k = try Kernels.init();
    defer k.deinit();

    var m: dsv41.Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.dsv4_rope_head_dim = 64;
    m.qat_off = false;
    m.act = .bfloat16;
    m.rope_kernel = try dsv41.buildKernel("dsv41_rope_tail", &.{ "x", "periods", "off", "scal" }, &.{"out"}, dsv41.ROPE_TAIL_SOURCE, dsv41.FP8_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.rope_kernel);

    var per: [32]f32 = undefined;
    for (&per, 0..) |*v, i| v.* = std.math.pow(f32, 10000, @as(f32, @floatFromInt(i)) / 32);
    const periods = try sc.keep(mlx.mlx_array_new_data(&per, &[_]c_int{32}, 1, .float32));

    const N: usize = 128;
    // Include normal rows, subnormal-floor rows, +/-0.0 rows, and 3.05*pow2 boundary rows.
    const raw_comp = try gpa.alloc(f32, N * 512);
    defer gpa.free(raw_comp);
    const raw_idx = try gpa.alloc(f32, N * 128);
    defer gpa.free(raw_idx);
    var prng = std.Random.DefaultPrng.init(0x71e2_ed41);
    const rnd = prng.random();
    for (0..N) |r| {
        const scale: f32 = switch (r % 5) {
            0 => 0.0,
            1 => 1e-6,
            2 => 0.51, // triggers max_lut == 3.05 < 3.5 on QK=2 pow2ceil
            3 => 12.0,
            else => 1.0,
        };
        for (0..512) |c| {
            const v = (rnd.float(f32) * 2.0 - 1.0) * scale;
            raw_comp[r * 512 + c] = if (r == 0 and c % 2 == 1) -0.0 else v;
        }
        for (0..128) |c| {
            const v = (rnd.float(f32) * 2.0 - 1.0) * scale;
            raw_idx[r * 128 + c] = if (r == 0 and c % 2 == 1) -0.0 else v;
        }
    }
    const x_comp = try sc.astype(try sc.keep(mlx.mlx_array_new_data(raw_comp.ptr, &[_]c_int{ ci(N), 512 }, 2, .float32)), .bfloat16);
    const x_idx = try sc.astype(try sc.keep(mlx.mlx_array_new_data(raw_idx.ptr, &[_]c_int{ ci(N), 128 }, 2, .float32)), .bfloat16);
    const q_comp = try dsv41.ropeQat(&sc, &m, x_comp, periods, try sc.i(0), 1.0, .fp4_e4m3, .bfloat16);
    const q_idx = try dsv41.ropeQat(&sc, &m, x_idx, periods, try sc.i(0), 1.0, .fp4_ue8m0, .bfloat16);

    const p_comp = try sc.keep(try packComp(&k, q_comp, s));
    const u_comp = try sc.keep(try unpackComp(&k, p_comp, s));
    const p_idx = try sc.keep(try packIdx(&k, q_idx, s));
    const u_idx = try sc.keep(try unpackIdx(&k, p_idx, s));
    try dsv41.evalAll(&.{ q_comp, u_comp, q_idx, u_idx });

    const orig_comp = @as([*]const u16, @ptrCast(mlx.mlx_array_data_bfloat16(q_comp).?))[0 .. N * 512];
    const got_comp = @as([*]const u16, @ptrCast(mlx.mlx_array_data_bfloat16(u_comp).?))[0 .. N * 512];
    try testing.expectEqualSlices(u16, orig_comp, got_comp);

    const orig_idx = @as([*]const u16, @ptrCast(mlx.mlx_array_data_bfloat16(q_idx).?))[0 .. N * 128];
    const got_idx = @as([*]const u16, @ptrCast(mlx.mlx_array_data_bfloat16(u_idx).?))[0 .. N * 128];
    try testing.expectEqualSlices(u16, orig_idx, got_idx);
}

test "dsv41 tiered_kv: Lower-O(1) compaction preserves anchors, chronological needles, and rolling tail" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const s = mlx.gpuStream();
    var sc = Scope.init(gpa, s);
    defer sc.deinit();

    const k = try Kernels.init();
    defer k.deinit();

    var m: dsv41.Dsv41Model = undefined;
    m.topk_tg = 256;
    m.topk_kernel = try dsv41.buildKernel("dsv41_topk", &.{"x"}, &.{"out"}, dsv41.TOPK_SOURCE, dsv41.TOPK_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(m.topk_kernel);

    const N: usize = CAP + STEP; // 4608 -> compacts to 4096
    const comp_host = try gpa.alloc(f32, N * 512);
    defer gpa.free(comp_host);
    const idx_host = try gpa.alloc(f32, N * 128);
    defer gpa.free(idx_host);
    for (0..N) |r| {
        // Encode the exact row index across two bf16-exact columns (< 256 each), low background energy elsewhere.
        const hi_id: f32 = @floatFromInt(r / 64);
        const lo_id: f32 = @floatFromInt(r % 64);
        const spike: f32 = if (r == 500 or r == 1200 or r == 2100) 50.0 else 0.01;
        comp_host[r * 512 + 0] = hi_id;
        comp_host[r * 512 + 1] = lo_id;
        for (2..512) |c| comp_host[r * 512 + c] = spike;
        idx_host[r * 128 + 0] = hi_id;
        idx_host[r * 128 + 1] = lo_id;
        for (2..128) |c| idx_host[r * 128 + c] = spike;
    }

    var comp_rows: dsv41.Rows = .{
        .buf = mlx.mlx_array_new(),
        .used = N,
        .cap = N,
        .width = 512,
        .dtype = .bfloat16,
    };
    defer if (comp_rows.buf.ctx != null) {
        _ = mlx.mlx_array_free(comp_rows.buf);
    };
    var idx_rows: dsv41.Rows = .{
        .buf = mlx.mlx_array_new(),
        .used = N,
        .cap = N,
        .width = 128,
        .dtype = .bfloat16,
    };
    defer if (idx_rows.buf.ctx != null) {
        _ = mlx.mlx_array_free(idx_rows.buf);
    };
    const cf = try sc.keep(mlx.mlx_array_new_data(comp_host.ptr, &[_]c_int{ ci(N), 512 }, 2, .float32));
    const kf = try sc.keep(mlx.mlx_array_new_data(idx_host.ptr, &[_]c_int{ ci(N), 128 }, 2, .float32));
    try mlx.check(mlx.mlx_astype(&comp_rows.buf, cf, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&idx_rows.buf, kf, .bfloat16, s));

    try compactPair(&sc, &m, &k, &comp_rows, &idx_rows, CAP);
    try testing.expectEqual(CAP, comp_rows.used);
    try testing.expectEqual(STEP, comp_rows.evicted);
    try testing.expectEqual(CAP, idx_rows.used);
    try testing.expectEqual(STEP, idx_rows.evicted);

    const out_c = try dsv41.hostF32(try sc.slice(comp_rows.buf, 0, 0, CAP));
    defer gpa.free(out_c);
    const rowId = struct {
        fn get(buf: []const f32, row: usize) usize {
            return @as(usize, @intFromFloat(buf[row * 512 + 0])) * 64 + @as(usize, @intFromFloat(buf[row * 512 + 1]));
        }
    }.get;
    // Anchors [0..256) preserved in exact order.
    for (0..ANCHOR) |r| try testing.expectEqual(r, rowId(out_c, r));
    // Rolling tail [4608 - 2048 .. 4608) preserved at [2048 .. 4096).
    for (0..RECENT) |t| try testing.expectEqual(N - RECENT + t, rowId(out_c, ANCHOR + SURPRISE + t));
    // Middle [256 .. 2048) strictly ascending and retains all 3 planted needle spikes (500, 1200, 2100).
    var prev: usize = ANCHOR - 1;
    var found: [3]bool = .{ false, false, false };
    for (ANCHOR..ANCHOR + SURPRISE) |r| {
        const id = rowId(out_c, r);
        try testing.expect(id > prev and id < N - RECENT);
        if (id == 500) found[0] = true;
        if (id == 1200) found[1] = true;
        if (id == 2100) found[2] = true;
        prev = id;
    }
    try testing.expect(found[0] and found[1] and found[2]);
}
