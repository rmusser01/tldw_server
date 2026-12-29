import Foundation

final class VMRegistry {
    private var records: [String: VMRecord] = [:]
    private var sources: [String: (template: String, workspace: String)] = [:]
    private let lock = NSLock()

    /// Claim an unused ID or return the original result of an equivalent completed create.
    func reserve(
        vmID: String, templatePath: String, workspacePath: String, metadata: VMOwnershipMetadata
    ) throws -> VMRecord? {
        lock.lock()
        defer { lock.unlock() }
        if let current = records[vmID] {
            guard current.state == "running", current.healthy,
                let source = sources[vmID],
                source.template == templatePath, source.workspace == workspacePath,
                current.metadata.matchesRequest(metadata)
            else {
                throw VZLinuxVMManagerError.idConflict
            }
            return current
        }
        sources[vmID] = (templatePath, workspacePath)
        records[vmID] = VMRecord(vmID: vmID, state: "booting", healthy: false, metadata: metadata)
        return nil
    }

    /// Claim teardown without holding the registry lock during the guest shutdown.
    func beginStop(vmID: String) throws -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let current = records[vmID] else { return false }
        guard current.state != "booting", current.state != "stopping" else {
            throw VZLinuxVMManagerError.idConflict
        }
        records[vmID] = VMRecord(
            vmID: vmID, state: "stopping", healthy: false, metadata: current.metadata,
            guestInfo: current.guestInfo, resourceSnapshot: current.resourceSnapshot
        )
        return true
    }

    @discardableResult
    func upsert(
        vmID: String,
        state: String,
        healthy: Bool,
        metadata: VMOwnershipMetadata? = nil,
        guestInfo: GuestAgentInfo? = nil,
        resourceSnapshot: VMResourceSnapshot? = nil,
        preserveGuestInfo: Bool = true,
        preserveResourceSnapshot: Bool = true
    ) -> VMRecord {
        lock.lock()
        defer { lock.unlock() }
        let existing = records[vmID]
        let existingMetadata = existing?.metadata ?? .unknown
        let resolvedGuestInfo = guestInfo ?? (preserveGuestInfo ? existing?.guestInfo : nil)
        let resolvedResourceSnapshot = resourceSnapshot ?? (preserveResourceSnapshot ? existing?.resourceSnapshot : nil)
        let updated = VMRecord(
            vmID: vmID,
            state: state,
            healthy: healthy,
            metadata: metadata ?? existingMetadata,
            guestInfo: resolvedGuestInfo,
            resourceSnapshot: resolvedResourceSnapshot
        )
        records[vmID] = updated
        return updated
    }

    func status(vmID: String) -> VMRecord? {
        lock.lock()
        defer { lock.unlock() }
        return records[vmID]
    }

    func list() -> [VMRecord] {
        lock.lock()
        defer { lock.unlock() }
        return records.values.sorted { $0.vmID < $1.vmID }
    }

    func remove(vmID: String) {
        lock.lock()
        defer { lock.unlock() }
        sources.removeValue(forKey: vmID)
        records.removeValue(forKey: vmID)
    }
}

extension VMOwnershipMetadata {
    /// Creation time is assigned by the helper and can differ after a lost response.
    fileprivate func matchesRequest(_ other: VMOwnershipMetadata) -> Bool {
        owner == other.owner && runtime == other.runtime && runID == other.runID && sessionID == other.sessionID
            && sessionMode == other.sessionMode && templateID == other.templateID && templatePath == other.templatePath
            && runManifestPath == other.runManifestPath && planningSource == other.planningSource
            && workspacePath == other.workspacePath && networkPolicy == other.networkPolicy
    }
}
