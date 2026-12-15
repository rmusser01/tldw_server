import Foundation

enum FrameBudget {
    static let control = 1 << 20
    static let maxOutput = 256 << 20

    /// JSON may escape a single control byte as six ASCII bytes.
    static func execReply(_ outputLimit: Int?) -> Int {
        guard let outputLimit, (1...maxOutput).contains(outputLimit) else {
            return control + 6 * maxOutput
        }
        return control + 6 * outputLimit
    }
}

enum FrameError: Error {
    case requestTooLarge
    case responseTooLarge
}

/// Consume a new chunk once, leaving any following frame in the slice.
struct FrameReader {
    private var payload = Data()

    mutating func take(_ bytes: inout ArraySlice<UInt8>, limit: Int) throws -> Data? {
        let newline = bytes.firstIndex(of: 0x0A)
        let part = bytes[..<(newline ?? bytes.endIndex)]
        let count = payload.count + part.count
        // A split CRLF can use one provisional byte beyond the payload limit.
        guard count <= limit || (count == limit + 1 && (part.last ?? payload.last) == 0x0D) else {
            throw FrameError.requestTooLarge
        }
        payload.append(contentsOf: part)
        bytes = bytes.dropFirst(part.count)
        guard newline != nil else { return nil }
        bytes = bytes.dropFirst()
        if payload.last == 0x0D { payload.removeLast() }
        return try finish(limit: limit)
    }

    /// Unix clients may also finish a request by closing the write half.
    mutating func finish(limit: Int) throws -> Data {
        guard payload.count <= limit else { throw FrameError.requestTooLarge }
        defer { payload = Data() }
        return payload
    }
}
