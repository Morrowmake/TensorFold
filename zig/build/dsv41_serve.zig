//! The installable DeepSeek-V4.1 CUDA pair on real images: tensorfold-dsv41 (rank 0) and tf-dsv41 (the other ranks).
const std = @import("std");
const family = @import("dsv41_cuda.zig");
const images = @import("dsv41_images.zig");

/// `dsv41-serve` installs both over the CUDA runtime `cuda`; family images come from -Ddsv41-nvcc or -Ddsv41-fatbins.
pub fn install(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, runtime_images: bool) void {
    const step = b.step("dsv41-serve", "Install tensorfold-dsv41 and tf-dsv41 over the CUDA runtime and family images");
    if (!runtime_images) return step.dependOn(&b.addFail("dsv41-serve needs the CUDA runtime's images: -Dnvcc=PATH or -Dfatbins=DIR").step);
    const im = images.built orelse {
        step.dependOn(&b.addFail("dsv41-serve needs -Ddsv41-nvcc=PATH or -Ddsv41-fatbins=DIR").step);
        return;
    };
    const dk = images.module(b, target, optimize, cuda, im);
    const tool = b.addExecutable(.{ .name = "tf-dsv41", .root_module = family.assemble(b, target, optimize, "tool_main.zig", cuda, dk) });
    step.dependOn(&b.addInstallArtifact(tool, .{}).step);
    const engine = family.assemble(b, target, optimize, "serve_engine.zig", cuda, dk);
    step.dependOn(&b.addInstallArtifact(@import("dsv41_draft.zig").serverOn(b, target, optimize, engine), .{}).step);
}
/// The family's serve engine behind the native server's registry (native/cuda.zig): the family's root over the
/// runtime `cuda` and the server's own shared modules — one instance of every file, as the house wiring keeps them
/// (`sys` arrives with the graph-wide walk). The family's real images when they were built, compile-only ones
/// otherwise; its load then refuses with BuiltWithoutKernels before any device work.
pub fn engineModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, api: *std.Build.Module, tp: *std.Build.Module, cfg_num: *std.Build.Module, engram_hash: *std.Build.Module, canon: *std.Build.Module) *std.Build.Module {
    const dk = if (images.built) |im|
        images.module(b, target, optimize, cuda, im)
    else
        family.kernelsModuleAt(b, target, optimize, cuda, false);
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/serve_engine.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "cuda", .module = cuda },
            .{ .name = "dsv41_kernels", .module = dk },
            .{ .name = "tp", .module = tp },
            .{ .name = "engine_api", .module = api },
            .{ .name = "tokenizer", .module = core.import_table.get("tokenizer").? },
        },
    });
    m.addImport("kv", @import("dsv41_state.zig").kvModuleAt(b, target, optimize, cuda, tp));
    // config.zig and engram_host.zig import these by name; the instances are the server's one pair, shared with
    // hy4-flash's served module (cuda_engines.zig), which roots the same two files.
    m.addImport("config_number", cfg_num);
    m.addImport("engram_hash_core", engram_hash);
    // partition.zig's canon (the server's shared instance) and the family's serve CLI root, whose `sampling`
    // sampling_pipe.zig shares. The serve root gets the server's `lanes` and `tokenizer` (one analysis each) and the
    // compilation's only `json`; the family's own builds wire the same names fresh, over in dsv41_draft.zig.
    m.addImport("canon", canon);
    const serve_json = b.createModule(.{ .root_source_file = b.path("zig/src/server/json.zig"), .target = target, .optimize = optimize });
    const fixtures = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/fixtures/serve/fixtures.zig"), .target = target, .optimize = optimize });
    // serve/root.zig reads the chat template as the `dsv41_chat` module: a fresh one here; where the native server
    // compiles too, its addTo overwrites json and the template with the server's own one analysis of each.
    const chat = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/serve/template.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "json", .module = serve_json }} });
    m.addImport("dsv41_serve", b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/serve/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "json", .module = serve_json },
            .{ .name = "tokenizer", .module = core.import_table.get("tokenizer").? },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "dsv41_serve_fixtures", .module = fixtures },
            .{ .name = "dsv41_chat", .module = chat },
        },
    }));
    return m;
}
