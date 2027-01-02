import Foundation
import Testing
import Virtualization
@testable import MacOSVZHelperDaemon

@Test func bootDriverStartsMachineForCanonicalBundleSpec() throws {
    let workspace = try bootDriverWorkspaceDirectory()
    let bundleDirectory = try bootDriverBundleDirectory()
    defer {
        try? FileManager.default.removeItem(at: bundleDirectory)
        try? FileManager.default.removeItem(at: workspace)
    }

    let machineProvider = RecordingVirtualMachineProvider()
    let driver = VirtualizationLinuxBootDriver(
        templateValidator: TemplateValidator(),
        configurationBuilder: VZLinuxConfigurationBuilder(),
        machineProvider: machineProvider
    )

    try driver.boot(
        vmID: "vm-bundle",
        templatePath: bundleDirectory.path(),
        workspacePath: workspace.path(),
        deadline: VMStartupDeadline(seconds: 5)
    )
    defer { try? driver.stop(vmID: "vm-bundle") }

    #expect(machineProvider.recordedConfigurations.count == 1)
    #expect(machineProvider.startCallCount == 1)
}

@Test func bootDriverStopsTrackedMachine() throws {
    let workspace = try bootDriverWorkspaceDirectory()
    let bundleDirectory = try bootDriverBundleDirectory()
    defer {
        try? FileManager.default.removeItem(at: bundleDirectory)
        try? FileManager.default.removeItem(at: workspace)
    }

    let machineProvider = RecordingVirtualMachineProvider()
    let driver = VirtualizationLinuxBootDriver(
        templateValidator: TemplateValidator(),
        configurationBuilder: VZLinuxConfigurationBuilder(),
        machineProvider: machineProvider
    )

    try driver.boot(
        vmID: "vm-stop",
        templatePath: bundleDirectory.path(),
        workspacePath: workspace.path(),
        deadline: VMStartupDeadline(seconds: 5)
    )

    try driver.stop(vmID: "vm-stop")

    #expect(machineProvider.stopCallCount == 1)
}

@Test func bootDriverPassesStartupTimeoutToMachine() throws {
    let workspace = try bootDriverWorkspaceDirectory()
    let bundleDirectory = try bootDriverBundleDirectory()
    defer {
        try? FileManager.default.removeItem(at: bundleDirectory)
        try? FileManager.default.removeItem(at: workspace)
    }

    let machineProvider = RecordingVirtualMachineProvider()
    let driver = VirtualizationLinuxBootDriver(
        templateValidator: TemplateValidator(),
        configurationBuilder: VZLinuxConfigurationBuilder(),
        machineProvider: machineProvider
    )

    try driver.boot(
        vmID: "vm-startup-timeout",
        templatePath: bundleDirectory.path(),
        workspacePath: workspace.path(),
        deadline: VMStartupDeadline(seconds: 9, now: { 0 })
    )
    defer { try? driver.stop(vmID: "vm-startup-timeout") }

    #expect(machineProvider.lastStartupTimeoutSeconds == 9)
}

private final class RecordingVirtualMachineProvider: VirtualMachineProviding {
    var onCreate: () -> Void = {}
    private(set) var recordedConfigurations: [VZVirtualMachineConfiguration] = []
    private(set) var startCallCount = 0
    private(set) var stopCallCount = 0
    private(set) var lastStartupTimeoutSeconds: TimeInterval?

    func makeVirtualMachine(configuration: VZVirtualMachineConfiguration) throws -> VirtualMachineControlling {
        onCreate()
        recordedConfigurations.append(configuration)
        return RecordingVirtualMachine(
            onStart: { timeout in
                self.startCallCount += 1
                self.lastStartupTimeoutSeconds = timeout
            },
            onStop: { self.stopCallCount += 1 }
        )
    }
}

private final class RecordingVirtualMachine: VirtualMachineControlling {
    private let onStart: (TimeInterval) -> Void
    private let onStop: () -> Void

    init(onStart: @escaping (TimeInterval) -> Void, onStop: @escaping () -> Void) {
        self.onStart = onStart
        self.onStop = onStop
    }

    func start(timeoutSeconds: TimeInterval) throws {
        onStart(timeoutSeconds)
    }

    func stop() throws {
        onStop()
    }

    func installSocketListener(_ listener: VZVirtioSocketListener, port: UInt32) throws {}
}

private func bootDriverWorkspaceDirectory() throws -> URL {
    let url = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        .appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private func bootDriverBundleDirectory() throws -> URL {
    let url = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        .appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    try Data("kernel".utf8).write(to: url.appendingPathComponent("kernel"))
    try Data("initrd".utf8).write(to: url.appendingPathComponent("initrd.img"))

    let rootfsURL = url.appendingPathComponent("rootfs.img")
    FileManager.default.createFile(atPath: rootfsURL.path(), contents: Data())
    let handle = try FileHandle(forWritingTo: rootfsURL)
    defer {
        try? handle.close()
    }
    try handle.truncate(atOffset: 8 * 1024 * 1024)

    let manifest = """
    {
      "bundle_version": "1",
      "boot_mode": "bundle",
      "kernel": "kernel",
      "initrd": "initrd.img",
      "rootfs": "rootfs.img",
      "guest_agent_path": "/usr/local/bin/tldw-agent-guest",
      "workspace_mount_tag": "workspace",
      "vsock_port": 1024
    }
    """
    try manifest.write(to: url.appendingPathComponent("manifest.json"), atomically: true, encoding: .utf8)
    return url
}

@Test func lateStartOnlyDiscardsSuccessfulMachines() throws {
    var stopped = 0
    let late = VMStartAttempt { stopped += 1 }
    #expect(throws: VirtualizationLinuxBootDriverError.self) { try late.wait(until: .now()) }
    #expect(stopped == 0)
    late.complete(.success(()))
    #expect(stopped == 1)

    let failed = VMStartAttempt { stopped += 1 }
    #expect(throws: VirtualizationLinuxBootDriverError.self) { try failed.wait(until: .now()) }
    failed.complete(.failure(TestBootDriverError.bootFailed))
    #expect(stopped == 1)

    let started = VMStartAttempt { stopped += 1 }
    started.complete(.success(()))
    try started.wait(until: .now() + 1)
    #expect(stopped == 1)

    let immediateFailure = VMStartAttempt { stopped += 1 }
    immediateFailure.complete(.failure(TestBootDriverError.bootFailed))
    #expect(throws: TestBootDriverError.self) { try immediateFailure.wait(until: .now() + 1) }
    #expect(stopped == 1)
}

@Test func configurationTimeReducesTheNativeStartBudget() throws {
    let workspace = try bootDriverWorkspaceDirectory()
    let bundleDirectory = try bootDriverBundleDirectory()
    defer {
        try? FileManager.default.removeItem(at: bundleDirectory)
        try? FileManager.default.removeItem(at: workspace)
    }

    for elapsed in [3.75, 4.0] {
        var now: TimeInterval = 50
        let provider = RecordingVirtualMachineProvider()
        provider.onCreate = { now += elapsed }
        let sessions = VSockSessionManager()
        let driver = VirtualizationLinuxBootDriver(machineProvider: provider, sessionManager: sessions)
        let deadline = VMStartupDeadline(seconds: 4, now: { now })
        func boot() throws {
            try driver.boot(
                vmID: "setup",
                templatePath: bundleDirectory.path(),
                workspacePath: workspace.path(),
                deadline: deadline
            )
        }
        if elapsed < 4 {
            try boot()
            #expect(provider.lastStartupTimeoutSeconds == 0.25)
            try driver.stop(vmID: "setup")
        } else {
            #expect(throws: VirtualizationLinuxBootDriverError.self) { try boot() }
            #expect(provider.startCallCount == 0)
        }
        #expect(!sessions.hasPreparedSession(vmID: "setup"))
    }
}

@Test func timedOutWaitDiscardsAnAlreadyDeliveredStartExactlyOnce() throws {
    var stops = 0
    let attempt = VMStartAttempt { stops += 1 }
    attempt.complete(.success(()))
    #expect(throws: VirtualizationLinuxBootDriverError.self) {
        try attempt.wait(until: .now())
    }
    #expect(stops == 1)
}
