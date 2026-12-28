import Dispatch
import Foundation
import Testing
import Virtualization

@testable import MacOSVZHelperDaemon

private final class LifecycleMachine: VirtualMachineControlling {
    var startFails = false
    var stopFailures = 0
    var stopCount = 0
    var onStop: (() -> Void)?
    func installSocketListener(_ listener: VZVirtioSocketListener, port: UInt32) throws {}
    func start(timeoutSeconds: TimeInterval) throws {
        if startFails { throw TestBootDriverError.bootFailed }
    }
    func stop() throws {
        stopCount += 1
        onStop?()
        if stopCount <= stopFailures { throw TestBootDriverError.bootFailed }
    }
}

private final class LifecycleProvider: VirtualMachineProviding {
    var disks: [URL] = []
    var machines: [LifecycleMachine] = []
    var failStart = false
    var failBuild = false
    var failedStops = 0
    func makeVirtualMachine(configuration: VZVirtualMachineConfiguration) throws -> VirtualMachineControlling {
        let device = try #require(configuration.storageDevices.first as? VZVirtioBlockDeviceConfiguration)
        let attachment = try #require(device.attachment as? VZDiskImageStorageDeviceAttachment)
        #expect(!attachment.isReadOnly)
        disks.append(attachment.url)
        if failBuild { throw TestBootDriverError.bootFailed }
        let machine = LifecycleMachine()
        machine.startFails = failStart
        machine.stopFailures = failedStops
        machines.append(machine)
        return machine
    }
}

private final class LifetimeFixture {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let provider = LifecycleProvider()
    let sessions = VSockSessionManager()
    let registry = VMRegistry()
    let source: URL
    let template: URL
    lazy var driver = VirtualizationLinuxBootDriver(machineProvider: provider, sessionManager: sessions)
    lazy var manager = VZLinuxVMManager(registry: registry, bootDriver: driver, guestBridge: ReadyGuestBridge())

    init(bundle: Bool = true) throws {
        let file = root.appendingPathComponent("disk.img")
        source = file
        template = bundle ? root : file
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try Data(repeating: 7, count: 1024 * 1024).write(to: file)
        if bundle {
            try Data("kernel".utf8).write(to: root.appendingPathComponent("kernel"))
            try """
            {"bundle_version":"1","boot_mode":"bundle","kernel":"kernel","rootfs":"disk.img",
             "guest_agent_path":"/usr/local/bin/agent","workspace_mount_tag":"workspace","vsock_port":1024}
            """.write(to: root.appendingPathComponent("manifest.json"), atomically: true, encoding: .utf8)
        }
    }

    @discardableResult
    func create(_ id: String, owner: String = "owner", createdAt: String = "first") throws -> VMRecord {
        let metadata = VMOwnershipMetadata(
            owner: owner, runtime: "vz_linux", runID: id, sessionID: "session", sessionMode: true,
            templateID: "test", templatePath: template.path, runManifestPath: "", planningSource: "",
            workspacePath: root.path, createdAt: createdAt
        )
        return try manager.createVM(
            vmID: id, templatePath: template.path, workspacePath: root.path,
            readinessTimeoutSeconds: 1, metadata: metadata)
    }

    deinit {
        for record in registry.list() { _ = try? manager.terminateVM(vmID: record.vmID) }
        try? FileManager.default.removeItem(at: root)
    }
}

@Test(arguments: [true, false])
func eachMachineOwnsItsWritableDisk(bundle: Bool) throws {
    let fixture = try LifetimeFixture(bundle: bundle)
    let original = try Data(contentsOf: fixture.source)
    try fixture.create("first")
    try fixture.create("second")
    let disks = fixture.provider.disks
    try #require(disks.count == 2)
    #expect(disks[0] != disks[1])
    #expect(!disks.contains(fixture.source))
    let writer = try FileHandle(forWritingTo: disks[0])
    try writer.write(contentsOf: Data("guest".utf8))
    try writer.close()
    #expect(try Data(contentsOf: fixture.source) == original)
    #expect(try Data(contentsOf: disks[1]) == original)
    #expect(try fixture.manager.terminateVM(vmID: "first"))
    #expect(!FileManager.default.fileExists(atPath: disks[0].path))
    #expect(FileManager.default.fileExists(atPath: disks[1].path))
    #expect(try fixture.manager.terminateVM(vmID: "second"))
    #expect(!FileManager.default.fileExists(atPath: disks[1].path))
}

@Test func retryAfterLostReplyKeepsOriginalMachine() throws {
    let fixture = try LifetimeFixture()
    let original = try fixture.create("vm")
    let retry = try fixture.create("vm", createdAt: "later")
    #expect(retry.metadata == original.metadata)
    #expect(throws: (any Error).self) { try fixture.create("vm", owner: "someone-else") }
    fixture.provider.failStart = true
    let again = try fixture.create("vm")
    #expect(again.metadata == original.metadata)
    #expect(fixture.provider.disks.count == 1)
    #expect(fixture.provider.machines[0].stopCount == 0)
    #expect(fixture.sessions.hasPreparedSession(vmID: "vm"))
}

@Test func failedStopRetainsMachineAndDiskForRetry() throws {
    let fixture = try LifetimeFixture()
    fixture.provider.failedStops = 1
    try fixture.create("vm")
    let path = try #require(fixture.provider.disks.first).path
    #expect(throws: (any Error).self) { try fixture.manager.terminateVM(vmID: "vm") }
    #expect(fixture.registry.status(vmID: "vm")?.healthy == false)
    #expect(FileManager.default.fileExists(atPath: path))
    #expect(fixture.sessions.hasPreparedSession(vmID: "vm"))
    #expect(throws: (any Error).self) { try fixture.create("vm") }
    #expect(try fixture.manager.terminateVM(vmID: "vm"))
    #expect(fixture.provider.machines[0].stopCount == 2)
    #expect(!fixture.sessions.hasPreparedSession(vmID: "vm"))
    #expect(!FileManager.default.fileExists(atPath: path))
    #expect(try !fixture.manager.terminateVM(vmID: "vm"))
}

@Test(arguments: [true, false])
func failedCreationCleansUpOnlyNewDisk(beforeStart: Bool) throws {
    let fixture = try LifetimeFixture()
    try fixture.create("live")
    fixture.provider.failBuild = beforeStart
    fixture.provider.failStart = !beforeStart
    #expect(throws: (any Error).self) { try fixture.create("new") }
    #expect(!fixture.sessions.hasPreparedSession(vmID: "new"))
    #expect(fixture.registry.status(vmID: "new") == nil)
    try #require(fixture.provider.disks.count == 2)
    #expect(!FileManager.default.fileExists(atPath: fixture.provider.disks[1].path))
    #expect(FileManager.default.fileExists(atPath: fixture.provider.disks[0].path))
    #expect(fixture.sessions.hasPreparedSession(vmID: "live"))
}

@Test func failedStartAndStopRetainResourcesUntilExplicitRetry() throws {
    let fixture = try LifetimeFixture()
    fixture.provider.failStart = true
    fixture.provider.failedStops = 1
    #expect(throws: (any Error).self) { try fixture.create("vm") }
    #expect(fixture.registry.status(vmID: "vm")?.healthy == false)
    #expect(fixture.sessions.hasPreparedSession(vmID: "vm"))
    #expect(try fixture.manager.terminateVM(vmID: "vm"))
    #expect(fixture.provider.machines.first?.stopCount == 2)
}

@Test func overlappingCreationCannotTakeOverBoot() throws {
    let registry = VMRegistry()
    let entered = DispatchSemaphore(value: 0)
    let finish = DispatchSemaphore(value: 0)
    let completed = DispatchSemaphore(value: 0)
    let driver = RecordingBootDriver { _ in
        entered.signal()
        _ = finish.wait(timeout: .now() + 2)
    }
    let manager = VZLinuxVMManager(registry: registry, bootDriver: driver, guestBridge: ReadyGuestBridge())
    @Sendable func create() throws -> VMRecord {
        try manager.createVM(vmID: "vm", templatePath: "/source", workspacePath: "/work", readinessTimeoutSeconds: 1)
    }
    DispatchQueue.global().async {
        defer { completed.signal() }
        do { _ = try create() } catch { Issue.record(error) }
    }
    try #require(entered.wait(timeout: .now() + 2) == .success)
    #expect(throws: (any Error).self) { try create() }
    #expect(throws: (any Error).self) { try manager.terminateVM(vmID: "vm") }
    finish.signal()
    #expect(completed.wait(timeout: .now() + 2) == .success)
    #expect(registry.status(vmID: "vm")?.healthy == true)
    #expect(driver.stoppedVMIDs.isEmpty)
}

@Test func guestStopAcknowledgementIsNotShutdown() throws {
    let queue = DispatchQueue(label: "test.vz.stop")
    var requested = 0
    var observations = 0
    try confirmVMStop(
        on: queue, timeoutSeconds: 1,
        isStopped: {
            dispatchPrecondition(condition: .onQueue(queue))
            observations += 1
            return observations == 3
        },
        requestIfPossible: {
            requested += 1
            return true
        }
    )
    #expect(observations == 3)
    #expect(requested == 1)
}

@Test(arguments: [true, false])
func unconfirmedGuestShutdownIsRetryable(canRequest: Bool) throws {
    let queue = DispatchQueue(label: "test.vz.timeout")
    #expect(throws: VZLinuxVMManagerError.self) {
        try confirmVMStop(on: queue, timeoutSeconds: 0, isStopped: { false }, requestIfPossible: { canRequest })
    }
    // A late callback means the retry only needs to observe the stopped state.
    try confirmVMStop(
        on: queue, timeoutSeconds: 0, isStopped: { true },
        requestIfPossible: {
            Issue.record("Requested shutdown twice")
            return false
        })
}

@Test func socketRetryRequiresTheSameOwnerTemplateAndWorkspace() throws {
    let registry = VMRegistry()
    var boots = 0
    let boot = RecordingBootDriver { _ in boots += 1 }
    let manager = VZLinuxVMManager(registry: registry, bootDriver: boot, guestBridge: ReadyGuestBridge())
    let server = UnixSocketServer(
        socketPath: "/tmp/vz-lifetime.sock",
        service: HelperService(
            registry: registry, vmManager: manager
        ))
    let original = [
        "vm_name": "same", "owner": "owner", "template": "/tmp/template.img",
        "workspace_path": "/tmp/work", "session_id": "active", "run_id": "one",
    ]
    func create(_ fields: [String: String]) throws -> [String: Any] {
        let request = try JSONSerialization.data(withJSONObject: [
            "operation": "create_vm", "protocol_version": "1", "request": fields,
        ])
        return try #require(JSONSerialization.jsonObject(with: server.handleRequestData(request)) as? [String: Any])
    }

    #expect(try create(original)["state"] as? String == "running")
    let metadata = registry.status(vmID: "same")?.metadata
    #expect(try create(original)["state"] as? String == "running")
    for key in ["template", "workspace_path", "session_id", "owner", "run_id"] {
        var changed = original
        changed[key] = "/tmp/other"
        #expect(try create(changed)["error_code"] as? String == "vm_id_conflict")
    }
    #expect(boots == 1)
    #expect(boot.stoppedVMIDs.isEmpty)
    #expect(registry.status(vmID: "same")?.metadata == metadata)
}

@Test func delayedShutdownRetainsTheMachineUntilCompletion() throws {
    let fixture = try LifetimeFixture()
    try fixture.create("slow")
    let machine = try #require(fixture.provider.machines.first)
    let entered = DispatchSemaphore(value: 0)
    let finish = DispatchSemaphore(value: 0)
    let done = DispatchSemaphore(value: 0)
    machine.onStop = {
        entered.signal()
        _ = finish.wait(timeout: .now() + 2)
    }
    let manager = fixture.manager
    DispatchQueue.global().async {
        defer { done.signal() }
        do { #expect(try manager.terminateVM(vmID: "slow")) } catch { Issue.record(error) }
    }
    try #require(entered.wait(timeout: .now() + 2) == .success)
    #expect(fixture.registry.status(vmID: "slow")?.state == "stopping")
    #expect(fixture.sessions.hasPreparedSession(vmID: "slow"))
    #expect(FileManager.default.fileExists(atPath: fixture.provider.disks[0].path))
    #expect(throws: VZLinuxVMManagerError.self) { try manager.terminateVM(vmID: "slow") }
    #expect(throws: VZLinuxVMManagerError.self) { try fixture.create("slow") }
    finish.signal()
    try #require(done.wait(timeout: .now() + 2) == .success)
    #expect(machine.stopCount == 1)
    #expect(fixture.registry.status(vmID: "slow") == nil)
    #expect(!FileManager.default.fileExists(atPath: fixture.provider.disks[0].path))
}

@Test func terminalStoppedStatesIncludeStoppedAndErrorOnly() {
    #expect(isTerminalStoppedState(.stopped))
    #expect(isTerminalStoppedState(.error))
    #expect(!isTerminalStoppedState(.running))
    #expect(!isTerminalStoppedState(.paused))
    #expect(!isTerminalStoppedState(.starting))
    #expect(!isTerminalStoppedState(.stopping))
}

@Test func stalledGuestEscalatesToForcedStopAfterGracePeriod() throws {
    let queue = DispatchQueue(label: "test.vz.force-escalate")
    var state: VZVirtualMachine.State = .running
    var requested = 0
    var forced = 0
    try confirmVMStop(
        on: queue,
        timeoutSeconds: 1.0,
        gracePeriodSeconds: 0.05,
        isStopped: { isTerminalStoppedState(state) },
        requestIfPossible: {
            requested += 1
            return true
        },
        forceStopIfPossible: { completion in
            forced += 1
            queue.asyncAfter(deadline: .now() + 0.02) {
                state = .stopped
                completion(nil)
            }
            return true
        }
    )
    #expect(requested == 1)
    #expect(forced == 1)
    #expect(state == .stopped)
}

@Test func unrequestableVMForcesStopImmediatelyAndAcceptsErrorState() throws {
    let queue = DispatchQueue(label: "test.vz.force-immediate")
    var state: VZVirtualMachine.State = .paused
    var forced = 0
    try confirmVMStop(
        on: queue,
        timeoutSeconds: 1.0,
        gracePeriodSeconds: 0.5,
        isStopped: { isTerminalStoppedState(state) },
        requestIfPossible: { false },
        forceStopIfPossible: { completion in
            forced += 1
            queue.async {
                state = .error
                completion(nil)
            }
            return true
        }
    )
    #expect(forced == 1)
    #expect(state == .error)
}

@Test func failedForceStopThrowsStopUnconfirmedWhenStillRunning() throws {
    let queue = DispatchQueue(label: "test.vz.force-fail")
    var forced = 0
    #expect(throws: VZLinuxVMManagerError.self) {
        try confirmVMStop(
            on: queue,
            timeoutSeconds: 0.5,
            gracePeriodSeconds: 0.02,
            isStopped: { false },
            requestIfPossible: { false },
            forceStopIfPossible: { completion in
                forced += 1
                queue.async {
                    completion(TestBootDriverError.bootFailed)
                }
                return true
            }
        )
    }
    #expect(forced == 1)
}
