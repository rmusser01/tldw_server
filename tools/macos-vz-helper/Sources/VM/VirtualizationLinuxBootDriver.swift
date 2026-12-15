import Dispatch
import Foundation
import Virtualization

protocol VirtualMachineControlling {
    func start(timeoutSeconds: TimeInterval) throws
    func stop() throws
    func installSocketListener(_ listener: VZVirtioSocketListener, port: UInt32) throws
}

protocol VirtualMachineProviding {
    func makeVirtualMachine(configuration: VZVirtualMachineConfiguration) throws -> VirtualMachineControlling
}

enum VirtualizationLinuxBootDriverError: Error {
    case socketDeviceMissing
    case startTimedOut(String)
}

/// Wait outside the VZ queue so it can deliver guest shutdown transitions.
/// Leave headroom inside the helper client's five-second transport deadline.
func confirmVMStop(
    on queue: DispatchQueue,
    timeoutSeconds: TimeInterval = 3,
    isStopped: () -> Bool,
    requestIfPossible: () throws -> Bool
) throws {
    let deadline = DispatchTime.now() + timeoutSeconds
    var requested = false
    while true {
        let stopped = try queue.sync {
            if isStopped() { return true }
            if !requested { requested = try requestIfPossible() }
            return false
        }
        if stopped { return }
        guard DispatchTime.now() < deadline else { throw VZLinuxVMManagerError.stopUnconfirmed }
        Thread.sleep(forTimeInterval: 0.02)
    }
}

private final class VZVirtualMachineController: VirtualMachineControlling {
    private let machine: VZVirtualMachine
    private let queue: DispatchQueue
    private let queueKey = DispatchSpecificKey<Bool>()

    init(machine: VZVirtualMachine, queue: DispatchQueue) {
        self.machine = machine
        self.queue = queue
        self.queue.setSpecific(key: queueKey, value: true)
    }

    func start(timeoutSeconds: TimeInterval) throws {
        let semaphore = DispatchSemaphore(value: 0)
        let resultLock = NSLock()
        var startResult: Result<Void, Error>?
        queue.async {
            self.machine.start { result in
                resultLock.lock()
                startResult = result
                resultLock.unlock()
                semaphore.signal()
            }
        }
        let timeout = max(timeoutSeconds, 0)
        let timedOut = semaphore.wait(timeout: .now() + timeout) == .timedOut
        if timedOut {
            throw VirtualizationLinuxBootDriverError.startTimedOut("vm_start_timed_out")
        }
        resultLock.lock()
        let result = startResult
        resultLock.unlock()
        if case let .failure(error) = result {
            throw error
        }
    }

    func stop() throws {
        guard DispatchQueue.getSpecific(key: queueKey) == nil else {
            throw VZLinuxVMManagerError.stopUnconfirmed
        }
        try confirmVMStop(
            on: queue,
            isStopped: { self.machine.state == .stopped },
            requestIfPossible: {
                guard self.machine.canRequestStop else { return false }
                try self.machine.requestStop()
                return true
            }
        )
    }

    func installSocketListener(_ listener: VZVirtioSocketListener, port: UInt32) throws {
        try syncOnQueue {
            guard let socketDevice = machine.socketDevices.first(where: { $0 is VZVirtioSocketDevice }) as? VZVirtioSocketDevice else {
                throw VirtualizationLinuxBootDriverError.socketDeviceMissing
            }
            socketDevice.setSocketListener(listener, forPort: port)
        }
    }

    private func syncOnQueue<T>(_ work: () throws -> T) throws -> T {
        if DispatchQueue.getSpecific(key: queueKey) == true {
            return try work()
        }
        return try queue.sync(execute: work)
    }
}

struct VZVirtualMachineProvider: VirtualMachineProviding {
    func makeVirtualMachine(configuration: VZVirtualMachineConfiguration) throws -> VirtualMachineControlling {
        try configuration.validate()
        let queue = DispatchQueue(label: "tldw.sandbox.vz.vm.\(UUID().uuidString)")
        let machine = VZVirtualMachine(configuration: configuration, queue: queue)
        return VZVirtualMachineController(machine: machine, queue: queue)
    }
}

final class VirtualizationLinuxBootDriver: VZBootDriving {
    private let templateValidator: TemplateValidator
    private let configurationBuilder: VZLinuxConfigurationBuilding
    private let machineProvider: VirtualMachineProviding
    private let sessionManager: VSockSessionManager
    private let connectionTokenFactory: () -> String

    private final class Resources {
        let disk: VMWritableDisk
        var machine: VirtualMachineControlling?
        var hasSession = false

        init(disk: VMWritableDisk) { self.disk = disk }
    }

    private let lock = NSLock()
    private var machines: [String: Resources] = [:]
    private var busy: Set<String> = []
    private let defaultWorkspaceRoot = "/workspace"

    init(
        templateValidator: TemplateValidator = TemplateValidator(),
        configurationBuilder: VZLinuxConfigurationBuilding = VZLinuxConfigurationBuilder(),
        machineProvider: VirtualMachineProviding = VZVirtualMachineProvider(),
        sessionManager: VSockSessionManager = VSockSessionManager(),
        connectionTokenFactory: @escaping () -> String = { UUID().uuidString }
    ) {
        self.templateValidator = templateValidator
        self.configurationBuilder = configurationBuilder
        self.machineProvider = machineProvider
        self.sessionManager = sessionManager
        self.connectionTokenFactory = connectionTokenFactory
    }

    @discardableResult
    func boot(vmID: String, templatePath: String, workspacePath: String, startupTimeoutSeconds: TimeInterval) throws -> VMResourceSnapshot {
        try claim(vmID, creating: true)
        defer { release(vmID) }

        let spec = try templateValidator.resolve(runtime: "vz_linux", templatePath: templatePath)
        let resources = try Resources(disk: VMWritableDisk())
        lock.withLock { machines[vmID] = resources }
        do {
            try resources.disk.stage(spec)
            return try start(
                vmID: vmID, resources: resources, spec: spec,
                workspacePath: workspacePath, startupTimeoutSeconds: startupTimeoutSeconds)
        } catch {
            do {
                try dispose(vmID: vmID, resources: resources)
            } catch {
                throw VZLinuxVMManagerError.stopUnconfirmed
            }
            throw error
        }
    }

    private func start(
        vmID: String, resources: Resources, spec: TemplateBootSpec,
        workspacePath: String, startupTimeoutSeconds: TimeInterval
    ) throws -> VMResourceSnapshot {
        let guestTransport = GuestTransportMetadata(
            vmID: vmID,
            connectionToken: connectionTokenFactory(),
            hostPort: spec.vsockPort,
            workspaceRoot: defaultWorkspaceRoot
        )
        let listener = sessionManager.prepareSession(
            vmID: vmID,
            connectionToken: guestTransport.connectionToken,
            port: spec.vsockPort,
            workspaceRoot: defaultWorkspaceRoot
        )
        resources.hasSession = true
        let configuration = try configurationBuilder.build(
            spec: spec,
            writableDisk: resources.disk,
            workspacePath: workspacePath,
            guestTransport: guestTransport
        )
        let machine = try machineProvider.makeVirtualMachine(configuration: configuration)
        resources.machine = machine
        try machine.installSocketListener(listener.listener, port: spec.vsockPort)
        try machine.start(timeoutSeconds: startupTimeoutSeconds)
        return VMResourceSnapshot(cpuCount: configuration.cpuCount, memorySizeBytes: configuration.memorySize)
    }

    func stop(vmID: String) throws {
        try claim(vmID, creating: false)
        defer { release(vmID) }
        if let resources = lock.withLock({ machines[vmID] }) {
            try dispose(vmID: vmID, resources: resources)
        }
    }

    private func dispose(vmID: String, resources: Resources) throws {
        try resources.machine?.stop()
        resources.machine = nil
        if resources.hasSession {
            sessionManager.removeSession(vmID: vmID)
            resources.hasSession = false
        }
        try resources.disk.remove()
        _ = lock.withLock { machines.removeValue(forKey: vmID) }
    }

    // Serialize only operations on the same ID. Never hold this lock across VM calls.
    private func claim(_ vmID: String, creating: Bool) throws {
        try lock.withLock {
            guard !creating || machines[vmID] == nil, busy.insert(vmID).inserted else {
                throw VZLinuxVMManagerError.idConflict
            }
        }
    }

    private func release(_ vmID: String) {
        _ = lock.withLock { busy.remove(vmID) }
    }
}
