import Foundation
import Testing
@testable import MacOSVZHelperDaemon

@Test func createVMRegistersBootingState() throws {
    let registry = VMRegistry()
    let bootDriver = RecordingBootDriver { vmID in
        let status = registry.status(vmID: vmID)
        #expect(status?.state == "booting")
        #expect(status?.healthy == false)
    }
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: bootDriver,
        guestBridge: ReadyGuestBridge()
    )

    _ = try manager.createVM(
        vmID: "vm-booting",
        templatePath: "/tmp/template.img",
        workspacePath: "/tmp/workspace",
        readinessTimeoutSeconds: 5
    )
}

@Test func guestReadinessTransitionsVMToRunning() throws {
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(),
        guestBridge: ReadyGuestBridge()
    )

    let result = try manager.createVM(
        vmID: "vm-ready",
        templatePath: "/tmp/template.img",
        workspacePath: "/tmp/workspace",
        readinessTimeoutSeconds: 5
    )

    #expect(result.vmID == "vm-ready")
    #expect(result.state == "running")
    #expect(result.healthy == true)
    let status = registry.status(vmID: "vm-ready")
    #expect(status?.state == "running")
    #expect(status?.healthy == true)
}

@Test func createVMPreservesBootResourceSnapshotWhenRunning() throws {
    let registry = VMRegistry()
    let resourceSnapshot = VMResourceSnapshot(cpuCount: 4, memorySizeBytes: 2_147_483_648)
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: RecordingBootDriver(resourceSnapshot: resourceSnapshot),
        guestBridge: ReadyGuestBridge()
    )

    let result = try manager.createVM(
        vmID: "vm-resource-snapshot",
        templatePath: "/tmp/template.img",
        workspacePath: "/tmp/workspace",
        readinessTimeoutSeconds: 5
    )
    let status = registry.status(vmID: "vm-resource-snapshot")

    #expect(result.resourceSnapshot == resourceSnapshot)
    #expect(status?.resourceSnapshot == resourceSnapshot)
}

@Test func createVMClearsStaleResourceSnapshotWhileBootingReusedVMID() throws {
    let registry = VMRegistry()
    registry.upsert(
        vmID: "vm-reused-resource-snapshot",
        state: "running",
        healthy: true,
        resourceSnapshot: VMResourceSnapshot(cpuCount: 8, memorySizeBytes: 4_294_967_296)
    )
    let bootDriver = RecordingBootDriver { vmID in
        let status = registry.status(vmID: vmID)
        #expect(status?.state == "booting")
        #expect(status?.resourceSnapshot == nil)
    }
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: bootDriver,
        guestBridge: ReadyGuestBridge()
    )

    // A still-registered machine cannot be replaced, even when its caller lost the reply.
    #expect(throws: VZLinuxVMManagerError.self) {
        try manager.createVM(
            vmID: "vm-reused-resource-snapshot", templatePath: "/tmp/template.img",
            workspacePath: "/tmp/workspace", readinessTimeoutSeconds: 5
        )
    }
    #expect(try manager.terminateVM(vmID: "vm-reused-resource-snapshot"))
    _ = try manager.createVM(
        vmID: "vm-reused-resource-snapshot",
        templatePath: "/tmp/template.img",
        workspacePath: "/tmp/workspace",
        readinessTimeoutSeconds: 5
    )
}

@Test func createVMPassesReadinessTimeoutToBootDriver() throws {
    let bootDriver = RecordingBootDriver()
    let manager = VZLinuxVMManager(
        registry: VMRegistry(),
        bootDriver: bootDriver,
        guestBridge: ReadyGuestBridge(),
        now: { 0 }
    )

    _ = try manager.createVM(
        vmID: "vm-timeout",
        templatePath: "/tmp/template.img",
        workspacePath: "/tmp/workspace",
        readinessTimeoutSeconds: 12
    )

    #expect(bootDriver.lastReadinessTimeoutSeconds == 12)
}

@Test func createVMRemovesBootingRecordWhenBootDriverFails() throws {
    let registry = VMRegistry()
    let bootDriver = FailingBootDriver()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: bootDriver,
        guestBridge: ReadyGuestBridge(),
        now: { 0 }
    )

    #expect(throws: TestBootDriverError.self) {
        _ = try manager.createVM(
            vmID: "vm-boot-failed",
            templatePath: "/tmp/template.img",
            workspacePath: "/tmp/workspace",
            readinessTimeoutSeconds: 7
        )
    }

    #expect(registry.status(vmID: "vm-boot-failed") == nil)
    #expect(bootDriver.stoppedVMIDs == ["vm-boot-failed"])
    #expect(bootDriver.lastReadinessTimeoutSeconds == 7)
}

@Test func createVMStopsBootedMachineWhenReadinessFails() throws {
    let registry = VMRegistry()
    let bootDriver = RecordingBootDriver()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: bootDriver,
        guestBridge: FailingGuestBridge(error: VSockSessionError.requestTimedOut("vm-readiness-failed"))
    )

    #expect(throws: VSockSessionError.self) {
        _ = try manager.createVM(
            vmID: "vm-readiness-failed",
            templatePath: "/tmp/template.img",
            workspacePath: "/tmp/workspace",
            readinessTimeoutSeconds: 5
        )
    }

    #expect(registry.status(vmID: "vm-readiness-failed") == nil)
    #expect(bootDriver.stoppedVMIDs == ["vm-readiness-failed"])
}

@Test func terminateVMRemovesRegistryState() throws {
    let registry = VMRegistry()
    let bootDriver = RecordingBootDriver()
    let manager = VZLinuxVMManager(
        registry: registry,
        bootDriver: bootDriver,
        guestBridge: ReadyGuestBridge()
    )

    _ = try manager.createVM(
        vmID: "vm-terminate",
        templatePath: "/tmp/template.img",
        workspacePath: "/tmp/workspace",
        readinessTimeoutSeconds: 5
    )

    let terminated = try manager.terminateVM(vmID: "vm-terminate")

    #expect(terminated == true)
    #expect(registry.status(vmID: "vm-terminate") == nil)
    #expect(bootDriver.stoppedVMIDs == ["vm-terminate"])
}

@Test func bootAndReadinessShareOneStartupBudget() throws {
    var now: TimeInterval = 100
    let boot = RecordingBootDriver { _ in now += 7.5 }
    var waits: [TimeInterval] = []
    let bridge = ReadyGuestBridge { seconds in
        waits.append(seconds)
        now += seconds
        throw VSockSessionError.requestTimedOut("slow")
    }
    let registry = VMRegistry()
    let manager = VZLinuxVMManager(registry: registry, bootDriver: boot, guestBridge: bridge, now: { now })
    #expect(throws: VSockSessionError.self) {
        try manager.createVM(vmID: "slow", templatePath: "t", workspacePath: "w", readinessTimeoutSeconds: 8)
    }
    #expect(waits == [0.5])
    #expect(now == 108)
    #expect(boot.stoppedVMIDs == ["slow"])
    #expect(registry.status(vmID: "slow") == nil)
}

@Test func exhaustedStartupDoesNotWaitOrPublishLateReadiness() throws {
    for elapsed in [5.0, 5.5, 4.0] {
        var now: TimeInterval = 12
        let boot = RecordingBootDriver { _ in now += elapsed }
        var waits = 0
        let bridge = ReadyGuestBridge { _ in
            waits += 1
            now += 2
        }
        let registry = VMRegistry()
        let manager = VZLinuxVMManager(registry: registry, bootDriver: boot, guestBridge: bridge, now: { now })
        #expect(throws: VSockSessionError.self) {
            try manager.createVM(vmID: "late", templatePath: "t", workspacePath: "w", readinessTimeoutSeconds: 5)
        }
        #expect(waits == (elapsed < 5 ? 1 : 0))
        #expect(boot.stoppedVMIDs == ["late"])
        #expect(registry.status(vmID: "late") == nil)
    }
}
