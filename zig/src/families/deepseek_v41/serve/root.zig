//! DeepSeek-V4.1's host-only serving side: tokenizer, chat encoding, DSML tool calls, exact sampler (zig/src/server).
pub const tokenizer = @import("tokenizer.zig");
/// The chat template as the `dsv41_chat` module, one instance per compilation: the native server roots it there
/// (server.zig) and the family's own builds wire it in dsv41_draft.zig's addImportsAt — a file may live in one module.
pub const template = @import("dsv41_chat");
pub const tools = @import("tools.zig");
pub const sampling = @import("sampling.zig");
/// The committed goldens and the mini tokenizer the server tests read.
pub const fixtures = @import("dsv41_serve_fixtures");

test {
    @import("std").testing.refAllDecls(@This());
    _ = @import("golden_test.zig");
}
