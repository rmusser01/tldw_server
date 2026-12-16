import Foundation

enum VSockSessionError: Error {
    case sessionNotFound(String)
    case connectionNotReady(String)
    case connectionRejected(String)
    case requestAlreadyInFlight(String)
    case requestTimedOut(String)
    case protocolMismatch
    case invalidMessage(String)
    case closed
}

protocol VSockChanneling: AnyObject {
    func startReading(_ handler: @escaping (Result<Data, Error>) -> Void)
    func writeLine(_ data: Data) throws
    func close()
}

/// A distinct identity for each attachment, including reconnects to the same VM.
private final class VSockAttachment {
    let channel: VSockChanneling
    var initialized = false

    init(_ channel: VSockChanneling) {
        self.channel = channel
    }
}

/// The caller retains its own result after the session releases the single request slot.
private final class VSockPendingRequest {
    let requestID: String
    let semaphore = DispatchSemaphore(value: 0)
    var result: Result<Data, Error>?

    init(requestID: String) {
        self.requestID = requestID
    }
}

private let maxAbandonedExecRequestIDs = 128
private let maxGuestCapabilityCount = 128
private let maxGuestCapabilityBytes = 256

final class VSockSession {
    let vmID: String
    let connectionToken: String
    let workspaceRoot: String
    let port: UInt32

    private let lock: NSLock
    private var attachment: VSockAttachment?
    private var ready = false
    private var readinessError: Error?
    private var pendingRequest: VSockPendingRequest?
    private var abandonedRequestIDs: Set<String> = []
    private var abandonedRequestIDOrder: [String] = []
    private var readinessWaiters: [DispatchSemaphore] = []
    private var guestInfo: GuestAgentInfo?

    init(
        vmID: String,
        connectionToken: String,
        workspaceRoot: String,
        port: UInt32,
        lock: NSLock = NSLock()
    ) {
        self.lock = lock
        self.vmID = vmID
        self.connectionToken = connectionToken
        self.workspaceRoot = workspaceRoot
        self.port = port
    }

    func attach(channel newChannel: VSockChanneling) {
        let next = VSockAttachment(newChannel)
        let previous = lock.withLock {
            let previous = attachment
            finishPendingLocked(.failure(VSockSessionError.closed))
            attachment = next
            ready = false
            readinessError = nil
            guestInfo = nil
            return previous
        }

        previous?.channel.close()
        newChannel.startReading { [weak self, weak next] result in
            guard let next else { return }
            self?.handleIncoming(result, from: next)
        }
    }

    var readinessWaiterCount: Int {
        lock.withLock { readinessWaiters.count }
    }

    func waitUntilReady(timeoutSeconds: TimeInterval) throws {
        let waiter = DispatchSemaphore(value: 0)
        let initialResult = lock.withLock { () -> Result<Void, Error>? in
            if let result = readinessResultLocked {
                return result
            }
            // A ready or failure transition must see us before we release the lock.
            readinessWaiters.append(waiter)
            return nil
        }
        if let initialResult {
            return try initialResult.get()
        }

        let timedOut = waiter.wait(timeout: .now() + timeoutSeconds) == .timedOut
        try lock.withLock {
            // A publisher can claim the waiter before it signals outside the lock.
            // Only report a timeout if this caller still owns its registration.
            if timedOut, let index = readinessWaiters.firstIndex(where: { $0 === waiter }) {
                readinessWaiters.remove(at: index)
                throw VSockSessionError.requestTimedOut(vmID)
            }
            guard let result = readinessResultLocked else {
                throw VSockSessionError.connectionNotReady(vmID)
            }
            try result.get()
        }
    }

    func sendExecRequest(_ requestData: Data, timeoutSeconds: TimeInterval) throws -> Data {
        let request = VSockPendingRequest(requestID: try extractRequestID(from: requestData))
        let activeChannel = try lock.withLock {
            guard ready, readinessError == nil, let attachment else {
                throw VSockSessionError.connectionNotReady(vmID)
            }
            guard pendingRequest == nil else {
                throw VSockSessionError.requestAlreadyInFlight(vmID)
            }
            pendingRequest = request
            return attachment.channel
        }

        do {
            try activeChannel.writeLine(requestData)
        } catch {
            lock.withLock {
                if pendingRequest === request {
                    rememberAbandonedRequestID(request.requestID)
                    finishPendingLocked(.failure(error))
                }
            }
        }

        let timedOut = request.semaphore.wait(timeout: .now() + timeoutSeconds) == .timedOut
        return try lock.withLock {
            if timedOut, pendingRequest === request {
                rememberAbandonedRequestID(request.requestID)
                finishPendingLocked(.failure(VSockSessionError.requestTimedOut(request.requestID)))
            }
            guard let result = request.result else {
                throw VSockSessionError.connectionNotReady(vmID)
            }
            return try result.get()
        }
    }

    // All completion paths run under the session lock. The first one wins.
    private func finishPendingLocked(_ result: Result<Data, Error>) {
        guard let request = pendingRequest else { return }
        pendingRequest = nil
        request.result = result
        request.semaphore.signal()
    }

    func currentGuestInfo() -> GuestAgentInfo? {
        lock.withLock {
            guestInfo
        }
    }

    private var readinessResultLocked: Result<Void, Error>? {
        if ready {
            return .success(())
        }
        if let readinessError {
            return .failure(readinessError)
        }
        return nil
    }

    private func handleIncoming(_ result: Result<Data, Error>, from source: VSockAttachment) {
        do {
            let line = try result.get()
            let payload = try decodeJSONObject(from: line)
            if let type = payload["type"] as? String {
                switch type {
                case "handshake", "reconnect":
                    try initialize(payload, type: type, from: source)
                case "ready":
                    try handleReady(payload, from: source)
                case "heartbeat":
                    try handleHeartbeat(payload, from: source)
                default:
                    throw VSockSessionError.invalidMessage(type)
                }
            } else if payload["request_id"] != nil, payload["exit_code"] != nil || payload["error_code"] != nil {
                try handleExecResponse(line, payload: payload, from: source)
            } else {
                throw VSockSessionError.invalidMessage("missing message type")
            }
        } catch {
            lock.withLock {
                guard attachment === source, readinessError == nil else { return }
                readinessError = error
                ready = false
                finishPendingLocked(.failure(error))
                signalReadinessWaitersLocked()
            }
        }
    }

    private func signalReadinessWaitersLocked() {
        for waiter in readinessWaiters { waiter.signal() }
        readinessWaiters.removeAll()
    }

    private func initialize(_ payload: [String: Any], type: String, from source: VSockAttachment) throws {
        try validateControlMessage(payload)
        let info = type == "handshake" ? parseGuestInfo(from: payload) : nil
        try writeJSONObject(
            [
                "protocol_version": guestProtocolVersion,
                "request_id": try requireString("request_id", in: payload),
                "type": type + "_ack",
                "status": "accepted",
                "vm_id": vmID,
            ], to: source)
        lock.withLock {
            guard attachment === source, readinessError == nil else { return }
            source.initialized = true
            guestInfo = info
        }
    }

    private func parseGuestInfo(from payload: [String: Any]) -> GuestAgentInfo {
        let capabilities = parseGuestCapabilities(from: payload)
        return GuestAgentInfo(
            guestVersion: optionalString("guest_version", in: payload),
            workspaceRoot: optionalString("workspace_root", in: payload),
            capabilities: capabilities.values,
            capabilitiesKnown: capabilities.known
        )
    }

    private func parseGuestCapabilities(from payload: [String: Any]) -> (known: Bool, values: [String]) {
        guard let rawCapabilities = payload["capabilities"] else {
            return (false, [])
        }
        guard let values = rawCapabilities as? [Any], values.count <= maxGuestCapabilityCount else {
            return (false, [])
        }

        var capabilities = Set<String>()
        capabilities.reserveCapacity(values.count)
        for value in values {
            guard let capability = value as? String,
                  !capability.isEmpty,
                  capability.utf8.count <= maxGuestCapabilityBytes else {
                return (false, [])
            }
            capabilities.insert(capability)
        }
        return (true, capabilities.sorted())
    }

    private func handleReady(_ payload: [String: Any], from source: VSockAttachment) throws {
        try validateProtocolVersion(payload)
        guard lock.withLock({ source.initialized }) else {
            throw VSockSessionError.connectionNotReady(vmID)
        }
        try writeJSONObject(
            [
                "protocol_version": guestProtocolVersion,
                "request_id": try requireString("request_id", in: payload),
                "status": "ready",
                "workspace_root": workspaceRoot,
            ], to: source)

        lock.withLock {
            guard attachment === source, readinessError == nil else { return }
            ready = true
            signalReadinessWaitersLocked()
        }
    }

    private func handleHeartbeat(_ payload: [String: Any], from source: VSockAttachment) throws {
        try validateProtocolVersion(payload)
        if let remoteVMID = payload["vm_id"] as? String, remoteVMID != vmID {
            throw VSockSessionError.connectionRejected(remoteVMID)
        }
        try writeJSONObject(
            [
                "protocol_version": guestProtocolVersion,
                "request_id": try requireString("request_id", in: payload),
                "type": "heartbeat",
                "status": "alive",
                "vm_id": vmID,
            ], to: source)
    }

    private func handleExecResponse(_ line: Data, payload: [String: Any], from source: VSockAttachment) throws {
        let requestID = try requireString("request_id", in: payload)
        try lock.withLock {
            guard attachment === source, readinessError == nil else { return }
            if pendingRequest?.requestID == requestID {
                finishPendingLocked(.success(line))
            } else if abandonedRequestIDs.remove(requestID) != nil {
                abandonedRequestIDOrder.removeAll { $0 == requestID }
            } else {
                throw VSockSessionError.invalidMessage(requestID)
            }
        }
    }

    private func rememberAbandonedRequestID(_ requestID: String) {
        if abandonedRequestIDs.insert(requestID).inserted {
            abandonedRequestIDOrder.append(requestID)
        }
        while abandonedRequestIDOrder.count > maxAbandonedExecRequestIDs {
            let evictedRequestID = abandonedRequestIDOrder.removeFirst()
            abandonedRequestIDs.remove(evictedRequestID)
        }
    }

    private func validateControlMessage(_ payload: [String: Any]) throws {
        try validateProtocolVersion(payload)
        let remoteVMID = try requireString("vm_id", in: payload)
        guard remoteVMID == vmID else {
            throw VSockSessionError.connectionRejected(remoteVMID)
        }
        let token = try requireString("connection_token", in: payload)
        guard token == connectionToken else {
            throw VSockSessionError.connectionRejected(remoteVMID)
        }
    }

    private func validateProtocolVersion(_ payload: [String: Any]) throws {
        let protocolVersion = try requireString("protocol_version", in: payload)
        guard protocolVersion == guestProtocolVersion else {
            throw VSockSessionError.protocolMismatch
        }
    }

    private func decodeJSONObject(from data: Data) throws -> [String: Any] {
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw VSockSessionError.invalidMessage("invalid_json")
        }
        return object
    }

    private func writeJSONObject(_ object: [String: Any], to source: VSockAttachment) throws {
        guard lock.withLock({ attachment === source && readinessError == nil }) else { return }
        // A write may race a replacement. Never redirect its reply to the new channel.
        try source.channel.writeLine(JSONSerialization.data(withJSONObject: object))
    }

    private func extractRequestID(from data: Data) throws -> String {
        let object = try decodeJSONObject(from: data)
        return try requireString("request_id", in: object)
    }

    private func requireString(_ key: String, in object: [String: Any]) throws -> String {
        guard let value = object[key] as? String, !value.isEmpty else {
            throw VSockSessionError.invalidMessage(key)
        }
        return value
    }

    private func optionalString(_ key: String, in object: [String: Any]) -> String? {
        guard let value = object[key] as? String, !value.isEmpty else {
            return nil
        }
        return value
    }
}

private extension NSLock {
    func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock()
        defer { unlock() }
        return try body()
    }
}
