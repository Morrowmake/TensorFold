//! PR-5's deq2 contract: the software e4m3 -> fp16 twin (attn_cuda.cu's e4m3_fp16, sm_80's replacement
//! for the sm_89+ `cvt.rn.f16x2.e4m3x2`) against the spec reference (engram_rows.e4m3, the c10-exact
//! fp8 -> f32 the Engram goldens validate), all 256 codes and the served power-of-2 scales.

const std = @import("std");
const er = @import("engram_rows.zig");

/// attn_cuda.cu's e4m3_fp16: the same bits the sm_80 kernel computes.
fn e4m3Fp16(v: u8) u16 {
    const sign: u16 = @as(u16, v & 0x80) << 8;
    const e: u4 = @truncate(v >> 3);
    const m: u3 = @truncate(v);
    if (e == 0) {
        const sub = [8]u16{ 0x0000, 0x1800, 0x1C00, 0x1E00, 0x2000, 0x2100, 0x2200, 0x2300 }; // m x 2^-9, exact
        return sign | sub[m];
    }
    if (e == 15 and m == 7) return sign | 0x7E00; // NaN, sign preserved (c10 semantics)
    return sign | ((@as(u16, e) + 8) << 10) | (@as(u16, m) << 7); // normals: bias 7 -> 15, mantissa 3 -> 10
}

test "deq2's software e4m3 -> fp16 matches the c10 reference over all 256 codes" {
    for (0..256) |v| {
        const code: u8 = @intCast(v);
        const bits = e4m3Fp16(code);
        const h: f16 = @bitCast(bits);
        const ref = er.e4m3(code);
        if (v == 0x7F or v == 0xFF) {
            try std.testing.expect(std.math.isNan(h)); // the two NaN codes: qNaN, sign preserved
            try std.testing.expectEqual(v >= 0x80, (bits & 0x8000) != 0);
            continue;
        }
        try std.testing.expect(std.math.isFinite(h)); // e4m3 has no inf: 448 max
        try std.testing.expectEqual(ref, @as(f32, h)); // every e4m3 value is an exact fp16
    }
}

test "deq2's bf16 tail: e4m3 x 2^e rounds where the Engram table's reference rounds" {
    for (0..256) |v| {
        const code: u8 = @intCast(v);
        if (v == 0x7F or v == 0xFF) continue; // the device's NaN payload is the hardware cvt's business (see the PR)
        const h: f32 = @floatCast(@as(f16, @bitCast(e4m3Fp16(code))));
        try std.testing.expectEqual(er.e4m3(code), h); // the fp16 step is lossless, so the tail multiplies the same f32
        var sc: u16 = 120;
        while (sc <= 142) : (sc += 1) { // UE8M0 exponent fields around the served range (255 is the reserved NaN)
            const s = er.scale(@intCast(sc));
            const want = er.bf16(er.e4m3(code) * s); // the Engram table's own formula (fillTable)
            const got = er.bf16(h * s); // the kernel's tail: fp16 -> f32, one fmul, bf16 RNE
            try std.testing.expectEqual(want, got);
        }
    }
}
