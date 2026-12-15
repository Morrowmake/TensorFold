//! `tf-dsv41-test pr5-sm80`: PR-5's sm_80 contracts on the device.
//!
//! deq2-sweep: attn_cuda.cu's software e4m3 -> fp16x2 (the sm_80 twin of the sm_89+ hardware cvt)
//! over all 256 codes at the served UE8M0 scales, against the spec reference here (engram_rows'
//! formulas, reimplemented so the device test stands alone).
//! topk-sm80: topk_cuda.cu's sm_80 fallback (one CTA streaming the row) makes the cluster kernel's
//! picks -- adversarial ties (all-equal rows, a tie block straddling the K-th image, +/-0, NaN,
//! +/-inf), all three modes, both position forms -- against the reference selection in Zig, then
//! times decode-shape top-k.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");

const Gpu = check.Gpu;
const tk = dsv41.ops.topk;

const K: i64 = 512;
const CB: i64 = 2048;
const BS: i64 = 8;

// -- the spec reference (engram_rows.zig's formulas, reimplemented to stand alone) -------------------------------

fn e4m3(b: u8) f32 {
    const w: u32 = @as(u32, b) << 24;
    const sign = w & 0x8000_0000;
    const nonsign = w & 0x7FFF_FFFF;
    var shift: u32 = @clz(nonsign);
    shift = if (shift > 4) shift - 4 else 0;
    const inf_nan: u32 = @bitCast((@as(i32, @bitCast(nonsign +% 0x0100_0000)) >> 8) & 0x7F80_0000);
    const zero: u32 = @bitCast(@as(i32, @bitCast(nonsign -% 1)) >> 31);
    return @bitCast(sign | ((((nonsign << @intCast(shift)) >> 4) +% ((0x78 -% shift) << 23) | inf_nan) & ~zero));
}

fn bf16(x: f32) u16 {
    // models the device tail: __float2bfloat16_rn canonicalizes NaN to 0x7fff regardless of the
    // fp16 NaN's sign, identically on the sm_80 twin and the sm_89+ hardware path (same function),
    // so the full word stays bit-comparable.
    if (std.math.isNan(x)) return 0x7FFF;
    const u: u32 = @bitCast(x);
    return @intCast((u +% (0x7FFF + ((u >> 16) & 1))) >> 16);
}

fn ue8m0(code: u8) f32 {
    if (code == 255) return std.math.nan(f32);
    if (code == 0) return 0x1p-127;
    return @bitCast(@as(u32, code) << 23);
}

// -- deq2-sweep --------------------------------------------------------------------------------------------------

pub fn runDeq2(gpu: Gpu, k: *const dsv41.Kernels) !void {
    const d = gpu.d;
    const fun = try k.mods[7].function("_ZN10dsv41_attn17deq2_sweep_kernelEPji");
    var stream = try cuda.Stream.init(d, false);
    defer stream.deinit();
    var out = try cuda.DeviceBuffer.alloc(d, 4 * 256);
    defer out.free();
    var host: [256]u32 = undefined;
    var bad: usize = 0;
    var nan_lo: u16 = 0;
    var nan_hi: u16 = 0;
    const codes = [_]u8{ 1, 8, 63, 100, 120, 124, 127, 130, 134, 140, 142, 200, 254 };
    for (codes) |sc| {
        var args: cuda.Args = .{};
        args.add(out.ptr);
        args.add(@as(i32, sc));
        try cuda.launch.launch(fun, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, stream, &args);
        try stream.synchronize();
        try out.download(0, std.mem.sliceAsBytes(&host));
        const s = ue8m0(sc);
        for (0..256) |c| {
            const lo = bf16(e4m3(@intCast(c)) * s);
            const hi = bf16(e4m3(@intCast(255 - c)) * s);
            const want: u32 = @as(u32, hi) << 16 | lo;
            const l: u16 = @truncate(host[c]);
            const h: u16 = @truncate(host[c] >> 16);
            if (c == 0x7F or c == 0xFF) nan_lo = l;
            if (255 - c == 0x7F or 255 - c == 0xFF) nan_hi = h;
            if (host[c] != want) {
                std.debug.print("deq2-sweep: sc {d} code {d}: {x:0>8} want {x:0>8}\n", .{ sc, c, host[c], want });
                bad += 1;
            }
        }
    }
    if (bad == 0) {
        std.debug.print("deq2-sweep: PASS (256 codes x {d} scales; e4m3 NaN lands as {x:0>4}/{x:0>4} bf16)\n", .{ codes.len, nan_hi, nan_lo });
        return;
    }
    std.debug.print("deq2-sweep: FAIL ({d} words)\n", .{bad});
    return error.TestFailed;
}

// -- topk-sm80: the fallback's picks vs the reference selection --------------------------------------------------

/// topk_cuda.cu's image(): s == 0 -> 0x80000000 (between the negatives and the positives), NaN above
/// +inf, negatives order-flipped, then the sign bit set (0 stays free for the missing sentinel).
fn image(s: f32) u32 {
    var b: i32 = @bitCast(s);
    if (s == 0) b = 0;
    if (s != s) b = @bitCast(@as(u32, 0x7FC00000));
    if (b < 0) b ^= 0x7FFFFFFF;
    return @as(u32, @bitCast(b)) ^ 0x80000000;
}

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s ^= r.s << 13;
        r.s ^= r.s >> 7;
        r.s ^= r.s << 17;
        return r.s;
    }
    fn unit(r: *Rng) f32 {
        return @as(f32, @floatFromInt(r.next() >> 40)) / @as(f32, 1 << 24);
    }
};

const Cand = struct { img: u32, e: i32, pp: i32 };

fn candLess(_: void, x: Cand, y: Cand) bool {
    if (x.img != y.img) return x.img > y.img; // image desc, then the lower entry wins the tie
    return x.e < y.e;
}

/// Row r's expected picks: the top-k by (image desc, entry asc), written in entry order, -1 padded.
fn expectedRow(a: std.mem.Allocator, srow: []const f32, cand_row: []const i32, nk: usize, k: usize, mode: u32, bs: i64, nvis: usize) ![]i32 {
    var cands: std.ArrayList(Cand) = .empty;
    defer cands.deinit(a);
    switch (mode) {
        0 => for (0..nk) |e| try cands.append(a, .{ .img = image(srow[e]), .e = @intCast(e), .pp = @intCast(e) }),
        2 => {
            const nb = (nk + @as(usize, @intCast(bs)) - 1) / @as(usize, @intCast(bs));
            for (0..nb) |e| {
                if (e * @as(usize, @intCast(bs)) >= nvis) continue;
                var m: f32 = 0;
                for (0..@intCast(bs)) |j| {
                    const p = e * @as(usize, @intCast(bs)) + j;
                    const v: f32 = if (p < nvis) srow[p] else -std.math.inf(f32);
                    m = if (j == 0) v else @max(m, v);
                }
                if (e == (nvis - 1) / @as(usize, @intCast(bs))) m = std.math.inf(f32); // the newest visible block
                try cands.append(a, .{ .img = image(m), .e = @intCast(e), .pp = @intCast(e) });
            }
        },
        3 => for (0..nk) |e| {
            const cb = cand_row[e / @as(usize, @intCast(bs))];
            if (cb < 0) continue;
            const pp = cb * @as(i32, @intCast(bs)) + @as(i32, @intCast(e % @as(usize, @intCast(bs))));
            try cands.append(a, .{ .img = image(srow[e]), .e = @intCast(e), .pp = pp });
        },
        else => unreachable,
    }
    std.mem.sort(Cand, cands.items, {}, candLess);
    const out = try a.alloc(i32, k);
    @memset(out, -1);
    var picks: std.ArrayList(i32) = .empty;
    defer picks.deinit(a);
    for (cands.items, 0..) |c, i| {
        if (i >= k) break;
        try picks.append(a, c.pp);
    }
    std.mem.sort(i32, picks.items, {}, std.sort.asc(i32)); // the kernel writes them in entry order
    @memcpy(out[0..picks.items.len], picks.items);
    return out;
}

const Shape = struct { name: []const u8, mode: u32, nk: usize, k: usize, pos64: bool, cand_cols: usize };

const shapes = [_]Shape{
    .{ .name = "select (mode 0, k 512, NK 32768, row windows)", .mode = 0, .nk = 32768, .k = 512, .pos64 = true, .cand_cols = 0 },
    .{ .name = "blocks (mode 2, CB 2048, NK 32768, row windows)", .mode = 2, .nk = 32768, .k = 2048, .pos64 = true, .cand_cols = 0 },
    .{ .name = "candidates (mode 3, k 512, NK 4096, one slot)", .mode = 3, .nk = 4096, .k = 512, .pos64 = false, .cand_cols = 512 },
};

/// Row r's scores and window: tie-heavy patterns (the cases the radix quota and scan order decide).
fn fillRow(rng: *Rng, srow: []f32, r: usize, nvis: usize) void {
    for (srow, 0..) |*v, e| {
        v.* = switch (r % 8) {
            0 => 1.0, // all equal: the K-th image ties across the whole row
            1 => if (e < 400) 2.0 else if (e < 800) 1.0 else -1.0, // the tie straddles the K-th image
            2 => switch (e % 17) { // NaN above +inf, zeros missing nothing, -inf at the bottom
                0 => std.math.nan(f32),
                1 => std.math.inf(f32),
                2 => 0.0,
                3 => -0.0,
                4 => -std.math.inf(f32),
                else => @floor(rng.unit() * 8.0) / 8.0,
            },
            3 => if (e % 2 == 0) 0.0 else -0.0, // every image equal
            4 => if (e < nvis) rng.unit() else -1.0, // a short window: everything visible outranks the tail
            5 => @floor(rng.unit() * 4.0) / 4.0, // duplicate-heavy
            6 => if (e % 10000 == 3) 0.5 else -std.math.inf(f32), // three picks, the rest missing
            else => if (e % 3 == 0) 0.5 else 0.25, // interleaved ties
        };
    }
}

fn topkPlan(nk: usize) [2]usize {
    const cl: usize = @max(1, @min(8, (nk + 4095) / 4096));
    var ept = @max(1, (nk + cl * 512 - 1) / (cl * 512));
    ept += 1 - ept % 2;
    return .{ cl, ept };
}

fn runShape(gpu: Gpu, k: *const dsv41.Kernels, stream: cuda.Stream, a: std.mem.Allocator, rng: *Rng, sh: Shape) !bool {
    const d = gpu.d;
    const o = k.others(stream);
    const R: usize = 8;
    const bs: i64 = BS;
    // scores [R, nk]; windows: the last row short, the rest full (mode 2's newest block moves with nvis)
    const host = try a.alloc(f32, R * sh.nk);
    defer a.free(host);
    var pos: [8]i64 = undefined;
    for (0..R) |r| {
        const nvis: usize = if (r == 4) 100 else sh.nk;
        fillRow(rng, host[r * sh.nk ..][0..sh.nk], r, nvis);
        pos[r] = @as(i64, @intCast(nvis)) - 1; // ratio 1: q + 1 = nvis
    }
    var s = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(host));
    defer s.free();
    const nb = (sh.nk + @as(usize, @intCast(bs)) - 1) / @as(usize, @intCast(bs));
    const cands: []i32 = try a.alloc(i32, R * sh.cand_cols);
    defer a.free(cands);
    var cbuf: ?cuda.DeviceBuffer = null;
    defer if (cbuf) |*c| c.free();
    if (sh.mode == 3) {
        for (0..R) |r| for (0..sh.cand_cols) |c| {
            // rows 0-5: every block a candidate; rows 6-7: the first 100 only (-1 after)
            const full = r < 6;
            cands[r * sh.cand_cols + c] = if (full or c < 100) @intCast(c) else -1;
        };
        cbuf = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(cands));
    }
    var pbuf = try cuda.DeviceBuffer.alloc(d, if (sh.pos64) 8 * R else 4);
    defer pbuf.free();
    if (sh.pos64) try pbuf.upload(0, std.mem.sliceAsBytes(&pos)) else try pbuf.upload(0, std.mem.asBytes(&@as(i32, @intCast(pos[0]))));
    const words = R * sh.k + R;
    var ob = try cuda.DeviceBuffer.alloc(d, 4 * words);
    defer ob.free();
    try ob.fill8(0xA5, stream.handle);
    const pl = topkPlan(if (sh.mode == 2) nb else sh.nk);
    const job: tk.Job = .{
        .s = s.ptr,
        .ss = @intCast(sh.nk),
        .cand = if (cbuf) |c| c.ptr else 0,
        .cs = @intCast(sh.cand_cols),
        .out = ob.ptr,
        .os = @intCast(sh.k),
        .cnt = if (sh.mode == 0) ob.ptr + 4 * R * sh.k else 0,
        .nk = @intCast(sh.nk),
        .k = @intCast(sh.k),
        .mode = @intCast(sh.mode),
        .ept = @intCast(pl[1]),
    };
    const args: tk.Args = .{ .job = .{ job, job }, .pos = pbuf.ptr, .pos64 = @intFromBool(sh.pos64), .ratio = 1, .bs = @intCast(bs) };
    try o.topK(args, 1, R, pl[0], @intCast(pl[1]));
    try stream.synchronize();
    const got = try a.alloc(u32, words);
    defer a.free(got);
    try ob.download(0, std.mem.sliceAsBytes(got));
    var bad: usize = 0;
    for (0..R) |r| {
        const nvis: usize = if (r == 4) 100 else sh.nk;
        const want = try expectedRow(a, host[r * sh.nk ..][0..sh.nk], cands[r * sh.cand_cols ..][0..sh.cand_cols], sh.nk, sh.k, sh.mode, bs, nvis);
        defer a.free(want);
        for (want, 0..) |w, i| if (@as(u32, @bitCast(w)) != got[r * sh.k + i]) {
            if (bad < 4) std.debug.print("  {s} row {d} word {d}: {d} want {d}\n", .{ sh.name, r, i, @as(i32, @bitCast(got[r * sh.k + i])), w });
            bad += 1;
        };
        if (sh.mode == 0) {
            var cnt: i32 = 0;
            for (want) |w| cnt += @intFromBool(w >= 0 and w < @as(i32, @intCast(nvis)));
            const got_cnt: i32 = @bitCast(got[R * sh.k + r]);
            if (got_cnt != cnt) {
                std.debug.print("  {s} row {d} cnt {d} want {d}\n", .{ sh.name, r, got_cnt, cnt });
                bad += 1;
            }
        }
    }
    if (bad == 0) std.debug.print("  {s}: PASS ({d} rows, CL {d} ept {d})\n", .{ sh.name, R, pl[0], pl[1] });
    return bad == 0;
}

/// decode-shape top-k: the served combined launch (select + blocks, jobs 2) at R 1 and 8, NK 8192.
fn perfCell(gpu: Gpu, k: *const dsv41.Kernels, stream: cuda.Stream, a: std.mem.Allocator) !void {
    const d = gpu.d;
    const o = k.others(stream);
    const nk: usize = 8192;
    const nb = nk / 8;
    for ([_]usize{ 1, 8 }) |R| {
        const host = try a.alloc(f32, R * nk);
        defer a.free(host);
        var rng: Rng = .{ .s = 0x9e3779b97f4a7c15 };
        for (host) |*v| v.* = rng.unit();
        var s = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(host));
        defer s.free();
        var pbuf = try cuda.DeviceBuffer.alloc(d, 8 * R);
        defer pbuf.free();
        const posv = try a.alloc(i64, R);
        defer a.free(posv);
        for (posv) |*x| x.* = @intCast(nk - 1);
        try pbuf.upload(0, std.mem.sliceAsBytes(posv));
        const words = R * @as(usize, @intCast(K)) + R + R * @as(usize, @intCast(CB));
        var ob = try cuda.DeviceBuffer.alloc(d, 4 * words);
        defer ob.free();
        const sel: tk.Job = .{ .s = s.ptr, .ss = @intCast(nk), .out = ob.ptr, .os = K, .cnt = ob.ptr + 4 * R * @as(usize, @intCast(K)), .nk = @intCast(nk), .k = K, .mode = 0, .ept = 0 };
        const blk: tk.Job = .{ .s = s.ptr, .ss = @intCast(nk), .out = ob.ptr + 4 * (R * @as(usize, @intCast(K)) + R), .os = CB, .cnt = 0, .nk = @intCast(nb), .k = CB, .mode = 2, .ept = 0 };
        var args: tk.Args = .{ .job = .{ sel, blk }, .pos = pbuf.ptr, .pos64 = 1, .ratio = 1, .bs = 8 };
        args.job[0].ept = @intCast(topkPlan(nk)[1]);
        args.job[1].ept = @intCast(topkPlan(nb)[1]);
        const cl = topkPlan(nk)[0];
        const ept: usize = @intCast(@max(topkPlan(nk)[1], topkPlan(nb)[1]));
        for (0..2) |_| try o.topK(args, 2, R, cl, ept);
        var ts: [64]f64 = undefined;
        for (0..ts.len) |i| {
            var t0 = try cuda.Event.init(d, true);
            defer t0.deinit();
            var t1 = try cuda.Event.init(d, true);
            defer t1.deinit();
            try t0.record(stream);
            try o.topK(args, 2, R, cl, ept);
            try t1.record(stream);
            try t1.synchronize();
            ts[i] = @as(f64, try cuda.Event.elapsedMs(t0, t1)) * 1000.0;
        }
        std.mem.sort(f64, &ts, {}, std.sort.asc(f64));
        std.debug.print("  topk decode NK {d}: R {d} median {d:.1} us (CL {d} ept {d})\n", .{ nk, R, ts[ts.len / 2], cl, ept });
    }
}

pub fn runTopk(gpu: Gpu, k: *const dsv41.Kernels, rest: []const [:0]const u8) !void {
    _ = rest;
    const gpa = gpu.gpa;
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var rng: Rng = .{ .s = 0x9e3779b97f4a7c15 };
    std.debug.print("topk-sm80: the fallback's picks vs the reference selection (R 8, adversarial ties)\n", .{});
    var ok = true;
    for (shapes) |sh| {
        _ = arena_state.reset(.retain_capacity);
        ok = try runShape(gpu, k, stream, arena_state.allocator(), &rng, sh) and ok;
    }
    _ = arena_state.reset(.retain_capacity);
    try perfCell(gpu, k, stream, arena_state.allocator());
    if (!ok) return error.TestFailed;
    std.debug.print("topk-sm80: PASS\n", .{});
}
