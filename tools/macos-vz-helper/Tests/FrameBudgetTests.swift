import Foundation
import Testing
@testable import MacOSVZHelperDaemon

@Test func controlRequestFrameBudget() throws {
    let server = UnixSocketServer(socketPath: "unused", service: HelperService())
    let request = Data(#"{"operation":"ping","protocol_version":"1","request":{}}"#.utf8)
    for length in [(1 << 20) - 1, 1 << 20, (1 << 20) + 1] {
        let frame = request + Data(repeating: 0x20, count: length - request.count)
        if length <= 1 << 20 {
            let reply = try server.handleRequestData(frame)
            #expect(String(decoding: reply, as: UTF8.self).contains("ok"))
        } else {
            #expect(throws: (any Error).self) { try server.handleRequestData(frame) }
        }
    }
}

@Test func frameBudgetCountsOnlyPayloadAndKeepsFollowingLine() throws {
    #expect(FrameBudget.control == 1 << 20)
    #expect(FrameBudget.execReply(nil) == (1 << 20) + 6 * (256 << 20))
    for limit in [FrameBudget.control, FrameBudget.execReply(8192)] {
        for length in [limit - 1, limit, limit + 1] {
            var reader = FrameReader()
            var full = Array(repeating: UInt8(0x20), count: length)
            if length > limit {
                var bytes = full[...]
                #expect(throws: FrameError.requestTooLarge) {
                    try reader.take(&bytes, limit: limit)
                }
                continue
            }
            full.append(0x0D)
            for start in stride(from: 0, to: full.count, by: 4095) {
                var chunk = full[start...].prefix(4095)
                let result = try reader.take(&chunk, limit: limit)
                #expect(result == nil)
            }
            var tail = Array("\n{}\n".utf8)[...]
            let frame = try reader.take(&tail, limit: limit)
            #expect(frame?.count == length)
            let next = try reader.take(&tail, limit: limit)
            #expect(next == Data("{}".utf8))
            #expect(tail.isEmpty)
        }
    }
}

@Test func provisionalCarriageReturnRequiresLineFeed() throws {
    var reader = FrameReader()
    var input = Array("abc\r".utf8)[...]
    let result = try reader.take(&input, limit: 3)
    #expect(result == nil)
    #expect(throws: FrameError.requestTooLarge) { try reader.finish(limit: 3) }
}
