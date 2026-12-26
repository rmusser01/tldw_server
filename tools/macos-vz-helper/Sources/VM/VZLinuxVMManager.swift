import Foundation

protocol VZBootDriving {
    @discardableResult
    func boot(vmID: String, templatePath: String, workspacePath: String, startupTimeoutSeconds: TimeInterval) throws -> VMResourceSnapshot
    func stop(vmID: String) throws
}

enum VZLinuxVMManagerError: Error {
    case bootNotImplemented
    case idConflict
    case stopUnconfirmed
}

final class PlaceholderVZBootDriver: VZBootDriving {
    @discardableResult
    func boot(vmID: String, templatePath: String, workspacePath: String, startupTimeoutSeconds: TimeInterval) throws -> VMResourceSnapshot {
        throw VZLinuxVMManagerError.bootNotImplemented
    }

    func stop(vmID: String) throws {}
}

final class VZLinuxVMManager {
    private let registry: VMRegistry
    private let bootDriver: VZBootDriving
    private let guestBridge: GuestBridging
    private let operationLock = NSLock()
    private var busyVMs = Set<String>()

    init(
        registry: VMRegistry = VMRegistry(),
        bootDriver: VZBootDriving? = nil,
        guestBridge: GuestBridging? = nil,
        sessionManager: VSockSessionManager = VSockSessionManager()
    ) {
        self.registry = registry
        self.bootDriver = bootDriver ?? VirtualizationLinuxBootDriver(sessionManager: sessionManager)
        self.guestBridge = guestBridge ?? VSockBridge(transport: sessionManager)
    }

    // Reject overlaps instead of letting waiters for one VM occupy every
    // socket worker or execute after their callers have timed out.
    private func beginOperation(_ vmID: String) throws {
        guard operationLock.withLock({ busyVMs.insert(vmID).inserted }) else {
            throw VSockSessionError.requestAlreadyInFlight(vmID)
        }
    }

    private func endOperation(_ vmID: String) {
        operationLock.withLock { _ = busyVMs.remove(vmID) }
    }

    @discardableResult
    func createVM(
        vmID: String,
        templatePath: String,
        workspacePath: String,
        readinessTimeoutSeconds: TimeInterval,
        metadata: VMOwnershipMetadata = .unknown
    ) throws -> VMRecord {
        if registry.status(vmID: vmID)?.state == "stopping" {
            _ = try registry.reserve(
                vmID: vmID, templatePath: templatePath, workspacePath: workspacePath, metadata: metadata
            )
        }
        try beginOperation(vmID)
        defer { endOperation(vmID) }
        if let existing = try registry.reserve(
            vmID: vmID, templatePath: templatePath, workspacePath: workspacePath, metadata: metadata
        ) {
            return existing
        }
        do {
            let resourceSnapshot = try bootDriver.boot(
                vmID: vmID,
                templatePath: templatePath,
                workspacePath: workspacePath,
                startupTimeoutSeconds: readinessTimeoutSeconds
            )
            try guestBridge.waitUntilReady(vmID: vmID, timeoutSeconds: readinessTimeoutSeconds)
            let guestInfo = guestBridge.guestInfo(vmID: vmID)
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
        if registry.status(vmID: vmID)?.state == "stopping" {
            _ = try registry.beginStop(vmID: vmID)
        }
        try beginOperation(vmID)
        defer { endOperation(vmID) }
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
        try beginOperation(vmID)
        defer { endOperation(vmID) }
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
