import Foundation

struct VMStartupDeadline {
    private let expiresAt: TimeInterval
    private let now: () -> TimeInterval

    init(seconds: TimeInterval, now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }) {
        self.now = now
        self.expiresAt = now() + seconds
    }

    var remaining: TimeInterval { max(0, expiresAt - now()) }
}

protocol VZBootDriving {
    @discardableResult
    func boot(vmID: String, templatePath: String, workspacePath: String, deadline: VMStartupDeadline) throws -> VMResourceSnapshot
    func stop(vmID: String) throws
}

enum VZLinuxVMManagerError: Error {
    case bootNotImplemented
    case idConflict
    case stopUnconfirmed
}

final class PlaceholderVZBootDriver: VZBootDriving {
    @discardableResult
    func boot(vmID: String, templatePath: String, workspacePath: String, deadline: VMStartupDeadline) throws -> VMResourceSnapshot {
        throw VZLinuxVMManagerError.bootNotImplemented
    }

    func stop(vmID: String) throws {}
}

final class VZLinuxVMManager {
    private let now: () -> TimeInterval
    private let registry: VMRegistry
    private let bootDriver: VZBootDriving
    private let guestBridge: GuestBridging

    init(
        registry: VMRegistry = VMRegistry(),
        bootDriver: VZBootDriving? = nil,
        guestBridge: GuestBridging? = nil,
        sessionManager: VSockSessionManager = VSockSessionManager(),
        now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
    ) {
        self.now = now
        self.registry = registry
        self.bootDriver = bootDriver ?? VirtualizationLinuxBootDriver(sessionManager: sessionManager)
        self.guestBridge = guestBridge ?? VSockBridge(transport: sessionManager)
    }

    @discardableResult
    func createVM(
        vmID: String,
        templatePath: String,
        workspacePath: String,
        readinessTimeoutSeconds: TimeInterval,
        metadata: VMOwnershipMetadata = .unknown
    ) throws -> VMRecord {
        if let existing = try registry.reserve(
            vmID: vmID, templatePath: templatePath, workspacePath: workspacePath, metadata: metadata
        ) {
            return existing
        }
        let deadline = VMStartupDeadline(seconds: readinessTimeoutSeconds, now: now)
        do {
            let resourceSnapshot = try bootDriver.boot(
                vmID: vmID,
                templatePath: templatePath,
                workspacePath: workspacePath,
                deadline: deadline
            )
            let remaining = deadline.remaining
            guard remaining > 0 else { throw VSockSessionError.requestTimedOut(vmID) }
            try guestBridge.waitUntilReady(vmID: vmID, timeoutSeconds: remaining)
            let guestInfo = guestBridge.guestInfo(vmID: vmID)
            guard deadline.remaining > 0 else { throw VSockSessionError.requestTimedOut(vmID) }
            return registry.upsert(
                vmID: vmID,
                state: "running",
                healthy: true,
                guestInfo: guestInfo,
                resourceSnapshot: resourceSnapshot,
                preserveGuestInfo: false
            )
        } catch VZLinuxVMManagerError.idConflict {
            // The driver rejected this reservation before taking ownership.
            registry.remove(vmID: vmID)
            throw VZLinuxVMManagerError.idConflict
        } catch VZLinuxVMManagerError.stopUnconfirmed {
            registry.upsert(vmID: vmID, state: "stop_failed", healthy: false)
            throw VZLinuxVMManagerError.stopUnconfirmed
        } catch {
            try stopOwnedVM(vmID: vmID)
            throw error
        }
    }

    func terminateVM(vmID: String) throws -> Bool {
        guard try registry.beginStop(vmID: vmID) else { return false }
        try stopOwnedVM(vmID: vmID)
        return true
    }

    private func stopOwnedVM(vmID: String) throws {
        do {
            try bootDriver.stop(vmID: vmID)
        } catch {
            registry.upsert(vmID: vmID, state: "stop_failed", healthy: false)
            throw VZLinuxVMManagerError.stopUnconfirmed
        }
        registry.remove(vmID: vmID)
    }

    func execGuest(
        vmID: String,
        argv: [String],
        cwd: String,
        env: [String: String],
        timeoutSeconds: TimeInterval,
        maxOutputBytes: Int? = nil
    ) throws -> GuestExecResult {
        guard let record = registry.status(vmID: vmID), record.healthy else {
            throw GuestBridgeError.guestExecNotImplemented
        }
        return try guestBridge.exec(
            vmID: vmID,
            argv: argv,
            cwd: cwd,
            env: env,
            timeoutSeconds: timeoutSeconds,
            maxOutputBytes: maxOutputBytes
        )
    }
}
