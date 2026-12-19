import Darwin
import Foundation
import Virtualization

final class VSockListener: NSObject, VZVirtioSocketListenerDelegate {
    let vmID: String
    let listener: VZVirtioSocketListener
    private weak var manager: VSockSessionManager?

    init(
        vmID: String,
        manager: VSockSessionManager,
        listener: VZVirtioSocketListener = VZVirtioSocketListener()
    ) {
        self.vmID = vmID
        self.manager = manager
        self.listener = listener
        super.init()
        self.listener.delegate = self
    }

    func listener(
        _ listener: VZVirtioSocketListener,
        shouldAcceptNewConnection connection: VZVirtioSocketConnection,
        from socketDevice: VZVirtioSocketDevice
    ) -> Bool {
        guard let manager else {
            connection.close()
            return false
        }
        return manager.accept(
            channel: FileHandleVSockChannel(connection: connection),
            for: vmID
        )
    }
}

final class FileHandleVSockChannel: VSockChanneling {
    private let connection: VZVirtioSocketConnection
    private let queue: DispatchQueue
    private var readSource: DispatchSourceRead?
    private var frame = FrameReader()

    init(connection: VZVirtioSocketConnection) {
        self.connection = connection
        self.queue = DispatchQueue(label: "vz.helper.vsock.\(UUID().uuidString)")
    }

    func startReading(
        limit: @escaping () -> Int,
        _ handler: @escaping (Result<Data, Error>) -> Void
    ) {
        let source = DispatchSource.makeReadSource(fileDescriptor: connection.fileDescriptor, queue: queue)
        source.setEventHandler { [weak self] in
            guard let self else { return }
            var chunk = [UInt8](repeating: 0, count: 4096)
            let readCount = Darwin.read(self.connection.fileDescriptor, &chunk, chunk.count)
            if readCount < 0 {
                if errno == EINTR || errno == EAGAIN {
                    return
                }
                handler(.failure(VSockSessionError.invalidMessage("read_error_\(errno)")))
                return
            }
            if readCount == 0 {
                handler(.failure(VSockSessionError.closed))
                return
            }

            var bytes = chunk.prefix(readCount)
            do {
                while !bytes.isEmpty {
                    if let line = try self.frame.take(&bytes, limit: limit()) {
                        handler(.success(line))
                    }
                }
            } catch {
                self.close()
                handler(.failure(VSockSessionError.invalidMessage("frame_too_large")))
            }
        }
        source.setCancelHandler { [connection] in
            connection.close()
        }
        readSource = source
        source.resume()
    }

    func writeLine(_ data: Data) throws {
        guard data.count <= FrameBudget.control else { throw FrameError.requestTooLarge }
        var line = data
        line.append(0x0A)
        try line.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress else {
                return
            }
            var bytesWritten = 0
            while bytesWritten < line.count {
                let result = Darwin.write(
                    connection.fileDescriptor,
                    baseAddress.advanced(by: bytesWritten),
                    line.count - bytesWritten
                )
                if result < 0 {
                    if errno == EINTR || errno == EAGAIN {
                        continue
                    }
                    throw VSockSessionError.invalidMessage("write_error_\(errno)")
                }
                if result == 0 {
                    throw VSockSessionError.closed
                }
                bytesWritten += result
            }
        }
    }

    func close() {
        readSource?.cancel()
        readSource = nil
        connection.close()
    }
}
